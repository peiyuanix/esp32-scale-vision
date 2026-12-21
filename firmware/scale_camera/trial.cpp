#include "trial.h"

#if SCALE_TRIAL_BUILD
#include <algorithm>
#include <FFat.h>
#include <HTTPClient.h>
#include <Preferences.h>
#include <WiFi.h>
#include <atomic>
#include <cmath>
#include <new>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_jpeg_dec.h"
#include "esp_partition.h"
#include "esp_random.h"
#include "wear_levelling.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/micro_profiler_interface.h"
#include "trial_assets.h"
#include "trial_secrets.h"

extern esp_err_t configureCamera(pixformat_t format, framesize_t size);

namespace {
constexpr int JpegWidth = 1600, JpegHeight = 1200;
constexpr int PortraitWidth = JpegHeight, PortraitHeight = JpegWidth;
constexpr int LocatorWidth = 192, LocatorHeight = 256;
constexpr int ReaderWidth = 96, ReaderHeight = 48;
constexpr size_t ReaderBytes = ReaderWidth * ReaderHeight;
constexpr size_t MaxJpeg = 512 * 1024;
constexpr size_t ReserveFlash = 3 * 1024 * 1024;
constexpr char QueueDirectory[] = "/scale-trial";
constexpr int NoReading = -1;
constexpr float LocatorThreshold = 0.30f;
constexpr float AnchorLocatorScore = 0.60f, ReuseReaderConfidence = 0.90f;
constexpr uint32_t ReuseWindowMs = 5000;
constexpr uint32_t SamplePeriod = 900, IdleSavePeriod = 60000;
constexpr uint32_t EndQuietPeriod = 3500, StablePeriod = 1000, EventLimit = 90000;

struct ReaderHead {
    int index = -1;
    float probability = 0;
};

struct ScreenPose {
    float x = 0, y = 0, scale = 1, angle = 0;
};

struct Measurement {
    int cents = NoReading;
    float score = 0, confidence = 0;
    ScreenPose locatorPose, cropPose;
    int capture = -1, decode = -1, preprocess = -1, locate = -1, rectify = -1, read = -1, total = -1;
    uint32_t time = 0, frameNumber = 0, heap = 0, psram = 0;
    const char* error = nullptr;
    bool hasPose = false, hasReaderInput = false, reusedPose = false;
    ReaderHead heads[5];
};

struct BufferedFrame {
    uint8_t* jpeg = nullptr;
    size_t size = 0;
    Measurement reading;
};

struct RamPacket {
    String id, json;
    uint8_t* body = nullptr;
    size_t size = 0;
    bool multipart = false;
};

class LocatorProfiler : public tflite::MicroProfilerInterface {
public:
    static constexpr uint32_t Capacity = 64;

    void start() { count = 0; truncated = false; active = true; }
    void stop() { active = false; }

    uint32_t BeginEvent(const char* tag) override {
        if (!active) return Capacity;
        if (count == Capacity) { truncated = true; return Capacity; }
        uint32_t index = count++;
        events[index] = {tag, micros(), 0};
        return index;
    }

    void EndEvent(uint32_t index) override {
        if (index < count) events[index].duration = micros() - events[index].start;
    }

    void appendJson(String& json) const {
        json += '[';
        for (uint32_t i = 0; i < count; ++i) {
            if (i) json += ',';
            json += "{\"op\":\""; json += events[i].tag;
            json += "\",\"us\":"; json += events[i].duration;
            json += '}';
        }
        json += ']';
    }

    bool complete(uint32_t expected) const { return !truncated && count == expected; }

private:
    struct Event { const char* tag; uint32_t start, duration; };
    Event events[Capacity];
    uint32_t count = 0;
    bool active = false, truncated = false;
};

LocatorProfiler locatorProfiler;
tflite::MicroMutableOpResolver<12> resolver;
tflite::MicroInterpreter* pose = nullptr;
tflite::MicroInterpreter* reader = nullptr;
uint8_t* gray = nullptr;
uint8_t* jpegBlock = nullptr;
// The camera loop copies this snapshot into an owning queue before the next inference.
uint8_t readerInput[ReaderBytes];
char device[24], boot[20];
bool ready = false, enabled = false, diskReady = false, queueReady = false, warmup = true;
QueueHandle_t ramQueue = nullptr;
int goodFixtures = 0, fixtureResults[2] = {NoReading, NoReading};
Measurement last;
BufferedFrame recent[3];
size_t recentSize = 0;
uint32_t frames = 0, eventCounter = 0, activeEvent = 0, eventStart = 0, lastActive = 0;
uint32_t nextSample = 0, lastIdleSaved = 0, stableSince = 0;
int candidate = NoReading, matches = 0;
bool reported = false;
bool waitingForIdle = false;
float screenX = -1, screenY = -1, idleBrightness = -1;
std::atomic<bool> paused{false};
std::atomic<int> lastHttp{0};
std::atomic<unsigned> sent{0}, dropped{0}, pending{0}, rejected{0};

int elapsed(uint32_t start) { return (micros() - start + 500) / 1000; }

bool registerOps() {
    return resolver.AddConv2D() == kTfLiteOk && resolver.AddDepthwiseConv2D() == kTfLiteOk &&
           resolver.AddShape() == kTfLiteOk && resolver.AddStridedSlice() == kTfLiteOk &&
           resolver.AddPack() == kTfLiteOk && resolver.AddDepthToSpace() == kTfLiteOk &&
           resolver.AddAdd() == kTfLiteOk && resolver.AddTanh() == kTfLiteOk &&
           resolver.AddMul() == kTfLiteOk && resolver.AddMaxPool2D() == kTfLiteOk &&
           resolver.AddReshape() == kTfLiteOk && resolver.AddFullyConnected() == kTfLiteOk;
}

tflite::MicroInterpreter* load(const uint8_t* bytes, size_t arenaSize,
                              tflite::MicroProfilerInterface* profiler = nullptr) {
    const auto* model = tflite::GetModel(bytes);
    if (model->version() != TFLITE_SCHEMA_VERSION) return nullptr;
    auto* arena = static_cast<uint8_t*>(heap_caps_aligned_alloc(16, arenaSize, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT));
    if (!arena) return nullptr;
    auto* interpreter = new (std::nothrow) tflite::MicroInterpreter(model, resolver, arena, arenaSize, nullptr, profiler);
    if (!interpreter || interpreter->AllocateTensors() != kTfLiteOk) {
        delete interpreter;
        free(arena);
        return nullptr;
    }
    return interpreter;
}

bool decodeJpeg(const uint8_t* jpeg, size_t size) {
    jpeg_dec_config_t config = DEFAULT_JPEG_DEC_CONFIG();
    config.block_enable = true;
    jpeg_dec_handle_t decoder = nullptr;
    if (jpeg_dec_open(&config, &decoder) != JPEG_ERR_OK) return false;
    jpeg_dec_io_t io = {};
    jpeg_dec_header_info_t info = {};
    io.inbuf = const_cast<uint8_t*>(jpeg);
    io.inbuf_len = size;
    io.outbuf = jpegBlock;
    int capacity = 0, blocks = 0;
    bool ok = jpeg_dec_parse_header(decoder, &io, &info) == JPEG_ERR_OK &&
              info.width == JpegWidth && info.height == JpegHeight &&
              jpeg_dec_get_outbuf_len(decoder, &capacity) == JPEG_ERR_OK &&
              capacity > 0 && capacity <= JpegWidth * 16 * 3 &&
              jpeg_dec_get_process_count(decoder, &blocks) == JPEG_ERR_OK && blocks > 0;
    size_t offset = 0;
    for (int block = 0; ok && block < blocks; ++block) {
        ok = jpeg_dec_process(decoder, &io) == JPEG_ERR_OK &&
             io.out_size > 0 && io.out_size <= capacity && io.out_size % 3 == 0;
        if (!ok) break;
        size_t count = min(size_t(io.out_size / 3), size_t(JpegWidth * JpegHeight) - offset);
        for (size_t i = 0; i < count; ++i) {
            const uint8_t* pixel = jpegBlock + 3 * i;
            gray[offset++] = (19589u * pixel[0] + 38470u * pixel[1] + 7471u * pixel[2] + 32768u) >> 16;
        }
        if ((block & 15) == 15) delay(1);
    }
    jpeg_dec_close(decoder);
    return ok && offset == JpegWidth * JpegHeight;
}

uint8_t portrait(int x, int y) {
    // Same reverse-and-transpose as the host evaluation.
    return gray[(JpegHeight - 1 - x) * JpegWidth + JpegWidth - 1 - y];
}

int8_t quant(float value, const TfLiteTensor* tensor) {
    return constrain(int(lroundf(value / tensor->params.scale)) + tensor->params.zero_point, -128, 127);
}

float dequant(const TfLiteTensor* tensor, int index) {
    return (tensor->data.int8[index] - tensor->params.zero_point) * tensor->params.scale;
}

void fillLocator() {
    auto* input = pose->input(0);
    // Each locator pixel spans 25 quarter-pixels along each portrait axis.
    for (int y = 0; y < LocatorHeight; ++y) {
        int y0 = 25*y, y1 = y0 + 25;
        for (int x = 0; x < LocatorWidth; ++x) {
            int x0 = 25*x, x1 = x0 + 25, sum = 0;
            for (int iy = y0 / 4; iy <= (y1 - 1) / 4; ++iy) {
                int wy = min(y1, 4*iy+4) - max(y0, 4*iy);
                for (int ix = x0 / 4; ix <= (x1 - 1) / 4; ++ix) {
                    int wx = min(x1, 4*ix+4) - max(x0, 4*ix);
                    sum += portrait(ix, iy) * wx * wy;
                }
            }
            input->data.int8[y * LocatorWidth + x] = quant(sum / 625.0f, input);
        }
    }
}

float pixelAt(float x, float y) {
    x = constrain(x, 0.0f, float(PortraitWidth - 1));
    y = constrain(y, 0.0f, float(PortraitHeight - 1));
    int x0 = int(x), y0 = int(y);
    int x1 = min(x0 + 1, PortraitWidth - 1), y1 = min(y0 + 1, PortraitHeight - 1);
    float dx = x - x0, dy = y - y0;
    return (1-dy) * ((1-dx)*portrait(x0,y0) + dx*portrait(x1,y0)) +
           dy * ((1-dx)*portrait(x0,y1) + dx*portrait(x1,y1));
}

ReaderHead classify(const TfLiteTensor* tensor) {
    int classes = tensor->dims->data[1], best = 0;
    for (int i = 1; i < classes; ++i)
        if (tensor->data.int8[i] > tensor->data.int8[best]) best = i;
    float sum = 0, peak = dequant(tensor, best);
    for (int i = 0; i < classes; ++i) sum += expf(dequant(tensor, i) - peak);
    return {best, 1.0f / sum};
}

void infer(const uint8_t* jpeg, size_t length, Measurement& m, bool profile = false,
           const Measurement* previous = nullptr) {
    uint32_t started = micros();
    bool decoded = decodeJpeg(jpeg, length);
    m.decode = elapsed(started);
    if (!decoded) { m.error = "jpeg_decode"; return; }
    started = micros();
    fillLocator();
    m.preprocess = elapsed(started);
    if (profile) locatorProfiler.start();
    started = micros();
    auto status = pose->Invoke();
    m.locate = elapsed(started);
    if (profile) locatorProfiler.stop();
    if (status != kTfLiteOk) { m.error = "locator_invoke"; return; }
    const auto* heat = pose->output(1);
    const auto* geometry = pose->output(0);
    int best = 0;
    for (int i = 1; i < 64*48; ++i)
        if (heat->data.int8[i] > heat->data.int8[best]) best = i;
    m.score = 1.0f / (1.0f + expf(-constrain(dequant(heat,best), -20.0f, 20.0f)));
    m.hasPose = true;
    int at = best * 5;
    m.locatorPose.y = (best / 48 + 0.5f + constrain(dequant(geometry,at), -1.2f, 1.2f)) * 25;
    m.locatorPose.x = (best % 48 + 0.5f + constrain(dequant(geometry,at+1), -1.2f, 1.2f)) * 25;
    m.locatorPose.scale = 1 + constrain(dequant(geometry,at+2), -0.32f, 0.45f);
    m.locatorPose.angle = atan2f(dequant(geometry,at+3), max(dequant(geometry,at+4), 0.1f));
    if (m.score >= LocatorThreshold) {
        m.cropPose = m.locatorPose;
    } else {
        // Bridge one missed detection by reading the current frame at the
        // immediately preceding verified position.
        if (!previous || previous->score < AnchorLocatorScore ||
            previous->confidence < ReuseReaderConfidence || previous->cents <= 0 ||
            m.frameNumber - previous->frameNumber != 1 || m.time - previous->time > ReuseWindowMs) return;
        m.cropPose = previous->locatorPose;
        m.reusedPose = true;
    }

    started = micros();
    const auto& crop = m.cropPose;
    float c = cosf(crop.angle) * crop.scale, s = sinf(crop.angle) * crop.scale;
    auto* input = reader->input(0);
    for (int y = 0; y < ReaderHeight; ++y) {
        for (int x = 0; x < ReaderWidth; ++x) {
            float u = x - (ReaderWidth-1)*0.5f, v = y - (ReaderHeight-1)*0.5f;
            input->data.int8[y*ReaderWidth+x] = quant(roundf(pixelAt(crop.x+c*u-s*v, crop.y+s*u+c*v)), input);
        }
    }
    m.rectify = elapsed(started);
    memcpy(readerInput, input->data.int8, ReaderBytes);
    m.hasReaderInput = true;
    started = micros();
    status = reader->Invoke();
    m.read = elapsed(started);
    if (status != kTfLiteOk) { m.error = "reader_invoke"; return; }
    for (int i = 0; i < 5; ++i) m.heads[i] = classify(reader->output(i));
    m.confidence = m.heads[3].probability;
    if (m.heads[3].index == 0) return;
    for (const auto& head : m.heads) m.confidence = min(m.confidence, head.probability);
    int hundredths = m.heads[0].index;
    int tens = m.heads[1].index;
    int ones = m.heads[2].index;
    int tenths = m.heads[4].index;
    int reading = (tens == 10 ? 0 : tens * 1000) + ones * 100 + tenths * 10 + hundredths;
    if (!m.reusedPose || (m.confidence >= ReuseReaderConfidence && reading == previous->cents)) m.cents = reading;
}

void runFixtures(String* profile = nullptr) {
    goodFixtures = 0;
    const uint8_t* fixtures[] = {fixtureDark, fixtureTilt};
    const size_t sizes[] = {sizeof(fixtureDark), sizeof(fixtureTilt)};
    if (profile) *profile += '[';
    for (int i = 0; i < 2; ++i) {
        Measurement m;
        infer(fixtures[i], sizes[i], m, profile != nullptr);
        fixtureResults[i] = m.cents;
        goodFixtures += fixtureResults[i] == fixtureExpectedCents[i];
        Serial.printf("Scale fixture %d: %d (err=%s), score=%.2f center=%.1f,%.1f stages=%d,%d,%d,%d,%d\n",
                      i, m.cents, m.error ? m.error : "-", m.score, m.locatorPose.x, m.locatorPose.y,
                      m.decode, m.preprocess, m.locate, m.rectify, m.read);
        if (profile) {
            if (i) *profile += ',';
            *profile += "{\"fixture\":"; *profile += i;
            *profile += ",\"locator_ms\":"; *profile += m.locate;
            *profile += ",\"reader_ms\":"; *profile += m.read;
            *profile += ",\"complete\":";
            uint32_t expected = tflite::GetModel(poseModelBytes)->subgraphs()->Get(0)->operators()->size();
            *profile += m.hasPose && locatorProfiler.complete(expected) ? "true" : "false";
            *profile += ",\"operators\":";
            if (m.locate >= 0) locatorProfiler.appendJson(*profile); else *profile += "[]";
            *profile += '}';
        }
    }
    if (profile) *profile += ']';
}

bool blankFatVolume() {
    auto* part = esp_partition_find_first(ESP_PARTITION_TYPE_DATA, ESP_PARTITION_SUBTYPE_DATA_FAT, "ffat");
    if (!part) return false;
    // Mounting an empty partition may initialize wear-level metadata even if
    // FAT mount fails. Inspect the logical data area, not those reserved pages.
    wl_handle_t handle = WL_INVALID_HANDLE;
    if (wl_mount(part,&handle) != ESP_OK) return false;
    auto* page = static_cast<uint8_t*>(malloc(4096));
    bool blank = page != nullptr;
    const size_t volumeSize = wl_size(handle);
    for (size_t offset = 0; offset < volumeSize && blank; offset += 4096) {
        size_t size = min(size_t(4096),volumeSize-offset);
        blank = wl_read(handle,offset,page,size) == ESP_OK &&
                std::all_of(page,page+size,[](uint8_t b){ return b == 0xff; });
        if ((offset & 65535) == 0) delay(1);
    }
    free(page);
    wl_unmount(handle);
    return blank;
}

void appendTime(String& json, const char* name, int value) {
    json += '"'; json += name; json += "\":";
    if (value >= 0) json += value; else json += "null";
}

void appendPose(String& json, const ScreenPose& pose) {
    json += "{\"x\":"; json += String(pose.x,3);
    json += ",\"y\":"; json += String(pose.y,3);
    json += ",\"scale\":"; json += String(pose.scale,5);
    json += ",\"angle_rad\":"; json += String(pose.angle,5);
}

String metrics(const Measurement& m, uint32_t event, const char* kind, bool stable, bool report) {
    String json;
    json.reserve(1200);
    json += "{\"device_id\":\""; json += device;
    json += "\",\"model_version\":\"locator-espnn-reader-int8\",\"frame_kind\":\""; json += kind;
    json += "\",\"uptime_ms\":"; json += m.time;
    json += ",\"frame_number\":"; json += m.frameNumber;
    if (event) { json += ",\"event_id\":\""; json += boot; json += '-'; json += event; json += '"'; }
    json += ",\"reading_kg\":"; json += m.cents >= 0 ? String(m.cents/100.0f,2) : String("null");
    json += ",\"locator_score\":"; json += String(m.score,3);
    if (m.hasPose) {
        json += ",\"locator_pose\":";
        appendPose(json,m.locatorPose);
        json += ",\"accepted\":"; json += m.score >= LocatorThreshold ? "true}" : "false}";
    }
    if (m.reusedPose) {
        json += ",\"reused_pose\":";
        appendPose(json,m.cropPose);
        json += '}';
    }
    json += ",\"reader_input_present\":"; json += m.hasReaderInput ? "true" : "false";
    json += ",\"reader_confidence\":"; json += String(m.confidence,3);
    if (m.heads[3].index >= 0) {
        constexpr const char* names[] = {"hundredths", "tens", "ones", "readable", "tenths"};
        json += ",\"reader_heads\":{";
        for (int i = 0; i < 5; ++i) {
            if (i) json += ',';
            json += '"'; json += names[i];
            json += "\":{\"class\":"; json += m.heads[i].index;
            json += ",\"confidence\":"; json += String(m.heads[i].probability,4);
            json += '}';
        }
        json += '}';
    }
    json += ",\"stable\":"; json += stable ? "true" : "false";
    json += ",\"measurement_report\":"; json += report ? "true" : "false";
    if (m.error) { json += ",\"error\":\""; json += m.error; json += '"'; }
    json += ",\"performance\":{\"heap_free_bytes\":"; json += m.heap;
    json += ",\"psram_free_bytes\":"; json += m.psram;
    json += ",\"stage_ms\":{";
    appendTime(json,"capture",m.capture); json += ',';
    appendTime(json,"jpeg_decode",m.decode); json += ',';
    appendTime(json,"preprocess",m.preprocess); json += ',';
    appendTime(json,"locator",m.locate); json += ',';
    appendTime(json,"rectify",m.rectify); json += ',';
    appendTime(json,"reader",m.read); json += ',';
    appendTime(json,"total",m.total); json += "}}}";
    return json;
}

// An FFat packet stores metadata, one newline, and the complete HTTP body.
// The separate extension leaves pending multipart packets intact on rollback.
constexpr char MultipartExtension[] = ".mpkt";
constexpr char LegacyExtension[] = ".pkt";

bool isQueuedPacket(const String& path) {
    return path.endsWith(LegacyExtension) || path.endsWith(MultipartExtension);
}

struct BodyPart {
    const uint8_t* data;
    size_t length;
};

static constexpr bool UploadConfigured = sizeof(TRIAL_UPLOAD_URL) > 1;

bool enqueue(const uint8_t* jpeg, size_t length, const Measurement& m, const uint8_t* input,
             uint32_t event, const char* kind, bool stable = false, bool report = false) {
    if (!UploadConfigured) {
        if (report && m.cents >= 0) {
            Serial.printf("Weigh-in: %.2f kg (event=%lu, frame=%lu)\n",
                          m.cents / 100.0f, static_cast<unsigned long>(event),
                          static_cast<unsigned long>(m.frameNumber));
        }
        return true;
    }
    if (!queueReady || length > MaxJpeg) {
        ++dropped;
        return false;
    }
    String id = String(boot) + "-" + m.frameNumber;
    String json = metrics(m,event,kind,stable,report);
    bool multipart = m.hasReaderInput;
    char first[160], between[170], end[65];
    BodyPart parts[] = {{jpeg,length}, {}, {}, {}, {}};
    if (multipart) {
        // The boundary incorporates the device boot nonce and frame number.
        snprintf(first,sizeof(first),"--scale-%s\r\nContent-Disposition: form-data; name=\"frame\"; filename=\"frame.jpg\"\r\n"
                 "Content-Type: image/jpeg\r\n\r\n",id.c_str());
        snprintf(between,sizeof(between),"\r\n--scale-%s\r\nContent-Disposition: form-data; name=\"reader_input\"; filename=\"reader.bin\"\r\n"
                 "Content-Type: application/octet-stream\r\n\r\n",id.c_str());
        snprintf(end,sizeof(end),"\r\n--scale-%s--\r\n",id.c_str());
        parts[0] = {reinterpret_cast<const uint8_t*>(first), strlen(first)};
        parts[1] = {jpeg, length};
        parts[2] = {reinterpret_cast<const uint8_t*>(between), strlen(between)};
        parts[3] = {input, ReaderBytes};
        parts[4] = {reinterpret_cast<const uint8_t*>(end), strlen(end)};
    }
    size_t bodySize = 0;
    for (const auto& part : parts) bodySize += part.length;
    if (!diskReady) {
        auto* packet = new (std::nothrow) RamPacket;
        if (!packet) { ++dropped; return false; }
        packet->body = static_cast<uint8_t*>(heap_caps_malloc(bodySize,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
        if (packet->body) {
            size_t offset = 0;
            for (const auto& part : parts) {
                if (part.length) memcpy(packet->body + offset, part.data, part.length);
                offset += part.length;
            }
            packet->size = bodySize;
            packet->multipart = multipart;
            packet->id = id;
            packet->json = json;
            ++pending;
            if (xQueueSend(ramQueue,&packet,0) == pdPASS) return true;
            --pending;
        }
        free(packet->body);
        delete packet;
        ++dropped;
        return false;
    }
    if (FFat.freeBytes() < ReserveFlash + bodySize + json.length() + 1) { ++dropped; return false; }
    String path = String(QueueDirectory) + "/" + id;
    String temporary = path + ".tmp";
    File file = FFat.open(temporary, FILE_WRITE);
    bool written = file &&
        file.write(reinterpret_cast<const uint8_t*>(json.c_str()),json.length()) == json.length() &&
        file.write(uint8_t('\n')) == 1;
    for (const auto& part : parts)
        if (written && part.length) written = file.write(part.data,part.length) == part.length;
    if (!written) {
        file.close();
        FFat.remove(temporary);
        ++dropped;
        return false;
    }
    file.flush();
    file.close();
    ++pending;
    if (!FFat.rename(temporary,path+(multipart ? MultipartExtension : LegacyExtension))) {
        --pending;
        FFat.remove(temporary);
        ++dropped;
        return false;
    }
    return true;
}

String queuedPath() {
    File directory = FFat.open(QueueDirectory);
    for (File entry = directory.openNextFile(); entry; entry = directory.openNextFile()) {
        String path = entry.path();
        if (isQueuedPacket(path)) return path;
    }
    return "";
}

int sendPacket(const String& id, const String& json, size_t length, bool multipart, File* file, uint8_t* body) {
    if (!UploadConfigured) return -1;
    WiFiClient socket;
    HTTPClient http;
    if (!http.begin(socket,String(TRIAL_UPLOAD_URL)+"/api/frames/"+id)) return -1;
    http.setConnectTimeout(1800);
    http.setTimeout(3500);
    if (sizeof(TRIAL_UPLOAD_TOKEN) > 1) {
        http.addHeader("Authorization","Bearer " TRIAL_UPLOAD_TOKEN);
    }
    http.addHeader("Content-Type", multipart ? String("multipart/form-data; boundary=scale-")+id : String("image/jpeg"));
    http.addHeader("X-Frame-Metadata",json);
    int code = file ? http.sendRequest("PUT",file,length) : http.PUT(body,length);
    http.end();
    return code;
}

bool rejectedByServer(int code) {
    return code == 409 || code == 413 || code == 415 || code == 422;
}

void uploadTask(void*) {
    for (;;) {
        if (!paused && WiFi.status() == WL_CONNECTED) {
            if (!diskReady) {
                RamPacket* packet = nullptr;
                if (xQueuePeek(ramQueue,&packet,0) == pdPASS) {
                    int code = sendPacket(packet->id,packet->json,packet->size,packet->multipart,nullptr,packet->body);
                    lastHttp = code;
                    if (code == 200 || code == 201 || rejectedByServer(code)) {
                        xQueueReceive(ramQueue,&packet,0);
                        if (rejectedByServer(code)) ++rejected; else ++sent;
                        --pending;
                        free(packet->body);
                        delete packet;
                    }
                }
            } else if (String path = queuedPath(); !path.isEmpty()) {
                File packet = FFat.open(path);
                String json = packet.readStringUntil('\n');
                size_t length = packet.size() - packet.position();
                String id = path.substring(path.lastIndexOf('/')+1,path.lastIndexOf('.'));
                if (packet && json.length() && length) {
                    int code = sendPacket(id,json,length,path.endsWith(MultipartExtension),&packet,nullptr);
                    lastHttp = code;
                    packet.close();
                    if (code == 200 || code == 201) {
                        if (FFat.remove(path)) { --pending; ++sent; }
                        vTaskDelay(pdMS_TO_TICKS(150));
                        continue;
                    }
                    if (rejectedByServer(code)) {
                        if (FFat.rename(path,path+".rejected")) { --pending; ++rejected; }
                    }
                }
            }
        }
        vTaskDelay(pdMS_TO_TICKS(2000));
    }
}

void clearRecent() {
    for (size_t i = 0; i < recentSize; ++i) free(recent[i].jpeg);
    recentSize = 0;
}

void remember(const camera_fb_t& frame, const Measurement& m) {
    if (frame.len > MaxJpeg) return;
    if (recentSize == 3) {
        free(recent[0].jpeg);
        recent[0] = recent[1]; recent[1] = recent[2]; --recentSize;
    }
    size_t size = frame.len + (m.hasReaderInput ? ReaderBytes : 0);
    auto* bytes = static_cast<uint8_t*>(heap_caps_malloc(size,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    if (!bytes) return;
    memcpy(bytes,frame.buf,frame.len);
    if (m.hasReaderInput) memcpy(bytes+frame.len,readerInput,ReaderBytes);
    recent[recentSize++] = {bytes,frame.len,m};
}

float screenBrightness() {
    if (screenX < 0 || screenY < 0) return -1;
    float sum = 0;
    for (int y = -9; y <= 9; y += 3)
        for (int x = -24; x <= 24; x += 3) sum += pixelAt(screenX+x,screenY+y);
    return sum / 119.0f;
}

void resetEvent() {
    activeEvent = 0;
    candidate = NoReading;
    matches = 0;
    reported = false;
}

void collectAutomatic(const camera_fb_t& frame, const Measurement& m) {
    bool valid = m.cents > 0 && m.confidence >= 0.60f;
    if (valid) { screenX = m.cropPose.x; screenY = m.cropPose.y; }
    float light = m.error ? -1 : screenBrightness();
    bool bright = light >= 0 && idleBrightness >= 0 && light > idleBrightness + 18;
    bool activity = valid || bright;
    if (waitingForIdle) {
        if (activity) lastActive = m.time;
        if (m.time-lastActive < EndQuietPeriod) return;
        waitingForIdle = false;
    }
    if (!activeEvent && activity) {
        activeEvent = ++eventCounter;
        eventStart = lastActive = m.time;
        for (size_t i = 0; i < recentSize; ++i)
            enqueue(recent[i].jpeg,recent[i].size,recent[i].reading,recent[i].jpeg+recent[i].size,activeEvent,"before");
        clearRecent();
    }
    if (!activeEvent) {
        if (light >= 0) idleBrightness = idleBrightness < 0 ? light : 0.9f*idleBrightness+0.1f*light;
        if (m.time - lastIdleSaved >= IdleSavePeriod) {
            if (enqueue(frame.buf,frame.len,m,readerInput,0,"idle")) lastIdleSaved = m.time;
        } else {
            remember(frame,m);
        }
        return;
    }
    if (activity) lastActive = m.time;
    if (!valid || m.cents != candidate) {
        candidate = valid ? m.cents : NoReading;
        matches = valid ? 1 : 0;
        stableSince = m.time;
    } else {
        ++matches;
    }
    bool stable = valid && matches >= 3 && m.time-stableSince >= StablePeriod;
    bool report = stable && !reported;
    if (enqueue(frame.buf,frame.len,m,readerInput,activeEvent,"weighing",stable,report) && report) reported = true;
    if (m.time-lastActive >= EndQuietPeriod) {
        resetEvent();
    } else if (m.time-eventStart >= EventLimit) {
        resetEvent();
        waitingForIdle = true;
    }
}

bool collect(bool manual) {
    uint32_t started = micros();
    if (warmup) {
        if (configureCamera(PIXFORMAT_JPEG,FRAMESIZE_UXGA) != ESP_OK) return false;
        for (int i = 0; i < 3; ++i) {
            camera_fb_t* stale = esp_camera_fb_get();
            if (stale) esp_camera_fb_return(stale);
        }
        warmup = false;
    }
    camera_fb_t* frame = esp_camera_fb_get();
    if (!frame) { warmup = true; return false; }
    if (frame->width != JpegWidth || frame->height != JpegHeight || frame->format != PIXFORMAT_JPEG) {
        esp_camera_fb_return(frame);
        warmup = true;
        return false;
    }
    Measurement m;
    m.capture = elapsed(started);
    m.time = millis();
    m.frameNumber = ++frames;
    infer(frame->buf,frame->len,m,false,&last);
    m.total = elapsed(started);
    m.heap = ESP.getFreeHeap();
    m.psram = ESP.getFreePsram();
    last = m;
    bool ok = true;
    if (manual) {
        if (m.cents >= 0) { screenX = m.cropPose.x; screenY = m.cropPose.y; }
        ok = enqueue(frame->buf,frame->len,m,readerInput,0,"manual");
    }
    else collectAutomatic(*frame,m);
    esp_camera_fb_return(frame);
    return ok;
}
} // namespace

void trialInit() {
    if (!psramFound() || !registerOps()) return;
    gray = static_cast<uint8_t*>(heap_caps_malloc(JpegWidth*JpegHeight,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    jpegBlock = static_cast<uint8_t*>(heap_caps_aligned_alloc(16,JpegWidth*16*3,MALLOC_CAP_INTERNAL|MALLOC_CAP_8BIT));
    if (!jpegBlock)
        jpegBlock = static_cast<uint8_t*>(heap_caps_aligned_alloc(16,JpegWidth*16*3,MALLOC_CAP_SPIRAM|MALLOC_CAP_8BIT));
    pose = load(poseModelBytes,1536*1024,&locatorProfiler);
    reader = load(readerModelBytes,768*1024);
    ready = gray && jpegBlock && pose && reader;
    if (!ready) return;
    uint64_t mac = ESP.getEfuseMac();
    snprintf(device,sizeof(device),"s3-%012llx",static_cast<unsigned long long>(mac & 0xffffffffffffULL));
    snprintf(boot,sizeof(boot),"%08lx%08lx",static_cast<unsigned long>(mac & 0xffffffff),static_cast<unsigned long>(esp_random()));
    if (!UploadConfigured) {
        queueReady = true;
    } else {
        diskReady = FFat.begin(false);
        if (!diskReady && blankFatVolume()) diskReady = FFat.begin(true);
        if (diskReady) {
            diskReady = FFat.exists(QueueDirectory) || FFat.mkdir(QueueDirectory);
            if (diskReady) {
                File directory = FFat.open(QueueDirectory);
                for (File entry = directory.openNextFile(); entry; entry = directory.openNextFile()) {
                    String path = entry.path();
                    entry.close();
                    if (isQueuedPacket(path)) ++pending;
                    else if (path.endsWith(".tmp")) FFat.remove(path);
                    else if (path.endsWith(".rejected")) ++rejected;
                }
            }
        }
        if (!diskReady) ramQueue = xQueueCreate(4,sizeof(RamPacket*));
        queueReady = (diskReady || ramQueue) && xTaskCreate(uploadTask,"scale-upload",8192,nullptr,1,nullptr) == pdPASS;
    }
    Preferences saved;
    if (saved.begin("scale_trial",true)) {
        bool previous = saved.getBool("enabled",false);
        saved.end();
        if (previous && queueReady) { runFixtures(); enabled = goodFixtures == 2; }
    }
}

void trialTick(bool suspended) {
    paused = suspended;
    if (suspended || !enabled || int32_t(millis()-nextSample) < 0) return;
    nextSample = millis()+SamplePeriod;
    collect(false);
}

bool trialCaptureOnce() {
    return ready && queueReady && collect(true);
}

bool trialSetEnabled(bool enable) {
    if (enable && (!ready || !queueReady || goodFixtures != 2)) return false;
    Preferences saved;
    if (!saved.begin("scale_trial",false)) return false;
    bool written = saved.putBool("enabled",enable) == 1;
    saved.end();
    if (!written) return false;
    enabled = enable;
    resetEvent();
    waitingForIdle = false;
    clearRecent();
    return true;
}

String trialSelfTest() {
    if (!ready) return trialStatus();
    String profile;
    profile.reserve(2600);
    runFixtures(&profile);
    String status = trialStatus();
    status.remove(status.length()-1);
    status += ",\"cpu_mhz\":"; status += getCpuFrequencyMhz();
    status += ",\"locator_profile\":"; status += profile;
    status += '}';
    return status;
}

String trialStatus() {
    char json[730];
    snprintf(json,sizeof(json),
      "{\"ready\":%s,\"enabled\":%s,\"disk_ready\":%s,\"queue_ready\":%s,\"fixture_pass\":%d,"
      "\"fixture_results_cents\":[%d,%d],\"event\":%lu,\"frames\":%lu,"
      "\"pending\":%u,\"sent\":%u,\"dropped\":%u,\"rejected\":%u,\"last_http\":%d,"
      "\"last_reading_cents\":%d,\"last_error\":\"%s\",\"last_locator_score\":%.3f,"
      "\"capture_ms\":%d,\"decode_ms\":%d,\"locator_ms\":%d,\"reader_ms\":%d,\"total_ms\":%d,"
      "\"heap_free\":%u,\"psram_free\":%u,\"pose_arena_used\":%u,\"reader_arena_used\":%u}",
      ready?"true":"false",enabled?"true":"false",diskReady?"true":"false",queueReady?"true":"false",goodFixtures,
      fixtureResults[0],fixtureResults[1],static_cast<unsigned long>(activeEvent),static_cast<unsigned long>(frames),
      pending.load(),sent.load(),dropped.load(),rejected.load(),lastHttp.load(),last.cents,last.error?last.error:"",last.score,
      last.capture,last.decode,last.locate,last.read,last.total,
      ESP.getFreeHeap(),ESP.getFreePsram(),
      pose?unsigned(pose->arena_used_bytes()):0,reader?unsigned(reader->arena_used_bytes()):0);
    return String(json);
}
#endif
