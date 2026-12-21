#include <Arduino.h>
#include <WiFi.h>
#include <WebServer.h>
#include <ESPmDNS.h>
#include <Preferences.h>
#include <Update.h>
#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_ota_ops.h"
#include "board_pins.h"
#include "local_config.h"
#include "trial.h"

WebServer server(80);
Preferences prefs;
static bool cameraOK = false, psramOK = false, apActive = false, mdnsActive = false;
static bool cameraInitialized = false;
static bool otaAppConfirmed = false;
static esp_err_t cameraError = ESP_FAIL;
static framesize_t activeJpegSize = FRAMESIZE_INVALID;
static framesize_t maxJpegSize = FRAMESIZE_INVALID;
static uint16_t sensorID = 0;
static unsigned long restartAt = 0, disconnectedAt = 0;
static String serialLine;
constexpr framesize_t DEFAULT_JPEG_SIZE = FRAMESIZE_UXGA;
#if SCALE_TRIAL_BUILD
constexpr const char *FW_VERSION = "scale-v3-trial";
#else
constexpr const char *FW_VERSION = "ota-v2-exp";
#endif
constexpr const char *FW_BUILD = __DATE__ " " __TIME__;

// Camera exposure / gain tuning (defaults match stock OV5640 behavior)
struct CameraTuning {
  bool custom = false;
  int8_t ae_level = 0;        // -5..5 on OV5640
  uint8_t aec = 1;            // 0=manual, 1=auto
  uint8_t aec2 = 1;           // 0=off, 1=on (night/DSP AEC)
  uint16_t aec_value = 300;   // 0..1200 (manual exposure)
  uint8_t agc = 1;            // 0=manual, 1=auto
  uint8_t agc_gain = 0;       // 0..30 (manual gain)
  uint8_t gainceiling = 2;    // 0=2x, 1=4x, 2=8x, 3=16x, 4=32x, 5=64x, 6=128x
  int8_t brightness = 0;      // -2..2
  int8_t contrast = 0;        // -2..2
};
static CameraTuning camTuning;

// OTA upload session state
static bool otaAuthorized = false;
static bool otaInProgress = false;
static bool otaSucceeded = false;
static size_t otaExpectedSize = UPDATE_SIZE_UNKNOWN;
static size_t otaBytesWritten = 0;
static String otaErrorMsg;

bool psramTest() {
  constexpr size_t N = 1024 * 1024;
  uint8_t *p = (uint8_t*)heap_caps_malloc(N, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!p) return false;
  for (size_t i=0; i<N; ++i) p[i] = uint8_t(i ^ (i >> 8) ^ (i >> 16));
  bool ok=true;
  for (size_t i=0; i<N; ++i) if (p[i] != uint8_t(i ^ (i >> 8) ^ (i >> 16))) { ok=false; break; }
  free(p);
  return ok;
}

bool validFrame(camera_fb_t *f) {
  return f && f->format == PIXFORMAT_GRAYSCALE && f->width == 320 &&
    f->height == 240 && f->len == f->width * f->height;
}

void loadCameraTuning() {
  if (!prefs.begin("scale_cam", true)) return;
  camTuning.custom = prefs.getBool("custom", false);
  if (camTuning.custom) {
    camTuning.ae_level = constrain((int)prefs.getChar("ae_level", 0), -5, 5);
    camTuning.aec = prefs.getUChar("aec", 1) ? 1 : 0;
    camTuning.aec2 = prefs.getUChar("aec2", 1) ? 1 : 0;
    camTuning.aec_value = constrain((int)prefs.getUShort("aec_value", 300), 0, 1200);
    camTuning.agc = prefs.getUChar("agc", 1) ? 1 : 0;
    camTuning.agc_gain = constrain((int)prefs.getUChar("agc_gain", 0), 0, 30);
    camTuning.gainceiling = constrain((int)prefs.getUChar("gainceiling", 2), 0, 6);
    camTuning.brightness = constrain((int)prefs.getChar("brightness", 0), -2, 2);
    camTuning.contrast = constrain((int)prefs.getChar("contrast", 0), -2, 2);
  }
  prefs.end();
}

void saveCameraTuning() {
  if (!prefs.begin("scale_cam", false)) return;
  prefs.putBool("custom", camTuning.custom);
  prefs.putChar("ae_level", camTuning.ae_level);
  prefs.putUChar("aec", camTuning.aec);
  prefs.putUChar("aec2", camTuning.aec2);
  prefs.putUShort("aec_value", camTuning.aec_value);
  prefs.putUChar("agc", camTuning.agc);
  prefs.putUChar("agc_gain", camTuning.agc_gain);
  prefs.putUChar("gainceiling", camTuning.gainceiling);
  prefs.putChar("brightness", camTuning.brightness);
  prefs.putChar("contrast", camTuning.contrast);
  prefs.end();
}

void applyCameraTuning() {
  if (!camTuning.custom || !cameraInitialized) return;
  sensor_t *s = esp_camera_sensor_get();
  if (!s) return;
  if (s->set_exposure_ctrl) s->set_exposure_ctrl(s, camTuning.aec);
  if (s->set_aec2) s->set_aec2(s, camTuning.aec2);
  if (s->set_ae_level) s->set_ae_level(s, camTuning.ae_level);
  if (!camTuning.aec && s->set_aec_value) s->set_aec_value(s, camTuning.aec_value);
  if (s->set_gain_ctrl) s->set_gain_ctrl(s, camTuning.agc);
  if (s->set_gainceiling) s->set_gainceiling(s, static_cast<gainceiling_t>(camTuning.gainceiling));
  if (!camTuning.agc && s->set_agc_gain) s->set_agc_gain(s, camTuning.agc_gain);
  if (s->set_brightness) s->set_brightness(s, camTuning.brightness);
  if (s->set_contrast) s->set_contrast(s, camTuning.contrast);
}

void readLiveExposure(int &liveAec, int &liveAgc) {
  liveAec = -1;
  liveAgc = -1;
  if (!cameraInitialized || sensorID != OV5640_PID) return;
  sensor_t *s = esp_camera_sensor_get();
  if (!s || !s->get_reg) return;
  int r0 = s->get_reg(s, 0x3500, 0x0F);
  int r1 = s->get_reg(s, 0x3501, 0xFF);
  int r2 = s->get_reg(s, 0x3502, 0xFF);
  if (r0 >= 0 && r1 >= 0 && r2 >= 0) {
    liveAec = ((r0 << 16) | (r1 << 8) | r2) >> 4; // exposure in line units
  }
  int g0 = s->get_reg(s, 0x350A, 0x03);
  int g1 = s->get_reg(s, 0x350B, 0xFF);
  if (g0 >= 0 && g1 >= 0) {
    liveAgc = (g0 << 8) | g1; // 16 = 1x gain
  }
}

esp_err_t configureCamera(pixformat_t format, framesize_t size) {
  if (cameraInitialized) {
    esp_camera_deinit();
    cameraInitialized = false;
  }

  camera_config_t c = {};
  c.pin_pwdn=CAM_PWDN; c.pin_reset=CAM_RESET; c.pin_xclk=CAM_XCLK;
  c.pin_sccb_sda=CAM_SIOD; c.pin_sccb_scl=CAM_SIOC;
  c.pin_d0=CAM_D0; c.pin_d1=CAM_D1; c.pin_d2=CAM_D2; c.pin_d3=CAM_D3;
  c.pin_d4=CAM_D4; c.pin_d5=CAM_D5; c.pin_d6=CAM_D6; c.pin_d7=CAM_D7;
  c.pin_vsync=CAM_VSYNC; c.pin_href=CAM_HREF; c.pin_pclk=CAM_PCLK;
  c.xclk_freq_hz=20000000;
  c.ledc_timer=LEDC_TIMER_0; c.ledc_channel=LEDC_CHANNEL_0;
  c.pixel_format=format; c.frame_size=size;
  c.jpeg_quality=12; c.fb_count=1;
  if (format == PIXFORMAT_JPEG) {
    const auto &dimensions=resolution[size];
    // Leave space for JPEG headers and detailed scenes even at small sizes.
    c.jpeg_buffer_size=size_t(dimensions.width)*dimensions.height/2+32*1024;
  }
  c.fb_location=psramFound() ? CAMERA_FB_IN_PSRAM : CAMERA_FB_IN_DRAM;
  c.grab_mode=CAMERA_GRAB_WHEN_EMPTY;
  esp_err_t result=esp_camera_init(&c);
  cameraInitialized=result == ESP_OK;
  activeJpegSize=cameraInitialized && format == PIXFORMAT_JPEG ? size : FRAMESIZE_INVALID;
  if (cameraInitialized) applyCameraTuning();
  return result;
}

void startCamera() {
  cameraOK=false;
  cameraError=configureCamera(PIXFORMAT_GRAYSCALE,FRAMESIZE_QVGA);
  if (cameraError != ESP_OK) return;
  sensor_t *s=esp_camera_sensor_get();
  if (s) {
    sensorID=s->id.PID;
    const auto *info=esp_camera_sensor_get_info(&s->id);
    maxJpegSize=info && info->support_jpeg ? info->max_size : FRAMESIZE_INVALID;
  }
  // Verify more than a successful sensor probe; require three complete frames.
  cameraOK=true;
  for (int i=0; i<3; ++i) {
    camera_fb_t *f=esp_camera_fb_get();
    if (!validFrame(f)) cameraOK=false;
    if (f) esp_camera_fb_return(f);
    delay(100);
  }
}

String statusJson() {
  const auto &jpegDimensions=resolution[DEFAULT_JPEG_SIZE];
  const auto &activeDimensions=resolution[activeJpegSize == FRAMESIZE_INVALID ? FRAMESIZE_QVGA : activeJpegSize];
  const esp_partition_t *running = esp_ota_get_running_partition();
  const esp_partition_t *nextPart = esp_ota_get_next_update_partition(nullptr);
  int liveAec = -1, liveAgc = -1;
  readLiveExposure(liveAec, liveAgc);
  char out[1024];
  snprintf(out,sizeof(out),
    "{\"fw_version\":\"%s\",\"fw_build\":\"%s\","
    "\"ota_partition\":\"%s\",\"ota_next_partition\":\"%s\",\"ota_max_bytes\":%u,"
    "\"chip\":\"%s\",\"cores\":%d,\"cpu_mhz\":%u,\"flash_bytes\":%u,"
    "\"psram_bytes\":%u,\"psram_free\":%u,\"psram_test\":%s,"
    "\"heap_free\":%u,\"camera_ok\":%s,\"camera_init_error\":%d,"
    "\"sensor_pid\":%u,\"format\":\"grayscale\",\"width\":320,\"height\":240,"
    "\"jpeg_width\":%u,\"jpeg_height\":%u,"
    "\"active_format\":\"%s\",\"active_width\":%u,\"active_height\":%u,"
    "\"cam_custom\":%s,\"ae_level\":%d,\"aec\":%u,\"aec2\":%u,\"aec_value\":%u,"
    "\"agc\":%u,\"agc_gain\":%u,\"gainceiling\":%u,\"brightness\":%d,\"contrast\":%d,"
    "\"live_aec_lines\":%d,\"live_agc_raw\":%d,"
    "\"wifi_connected\":%s,\"ip\":\"%s\",\"rssi\":%d,\"uptime_ms\":%lu}",
    FW_VERSION, FW_BUILD,
    running ? running->label : "unknown",
    nextPart ? nextPart->label : "none",
    nextPart ? unsigned(nextPart->size) : 0u,
    ESP.getChipModel(),ESP.getChipCores(),ESP.getCpuFreqMHz(),ESP.getFlashChipSize(),
    ESP.getPsramSize(),ESP.getFreePsram(),psramOK?"true":"false",ESP.getFreeHeap(),
    cameraOK?"true":"false",(int)cameraError,sensorID,unsigned(jpegDimensions.width),unsigned(jpegDimensions.height),
    activeJpegSize == FRAMESIZE_INVALID ? "grayscale" : "jpeg",
    unsigned(activeDimensions.width),unsigned(activeDimensions.height),
    camTuning.custom ? "true" : "false", (int)camTuning.ae_level,
    unsigned(camTuning.aec), unsigned(camTuning.aec2), unsigned(camTuning.aec_value),
    unsigned(camTuning.agc), unsigned(camTuning.agc_gain), unsigned(camTuning.gainceiling),
    (int)camTuning.brightness, (int)camTuning.contrast,
    liveAec, liveAgc,
    WiFi.status()==WL_CONNECTED?"true":"false",WiFi.localIP().toString().c_str(),
    WiFi.status()==WL_CONNECTED?WiFi.RSSI():0,millis());
  return String(out);
}

bool checkAuthHeader() {
  return server.header("Authorization") == String("Bearer ") + CAMERA_TOKEN;
}

bool authorised() {
  if (checkAuthHeader()) return true;
  server.send(401,"text/plain","Unauthorised");
  return false;
}
bool onSetupAP() {
  return apActive && server.client().localIP() == WiFi.softAPIP();
}
void handleCapture() {
  if (!authorised()) return;
  if (activeJpegSize != FRAMESIZE_INVALID) startCamera();
  if (!cameraOK) { server.send(503,"text/plain","Camera not ready"); return; }
  // Drop a queued frame taken before the request, then capture a fresh frame.
  camera_fb_t *old=esp_camera_fb_get();
  if (old) esp_camera_fb_return(old);
  camera_fb_t *f=esp_camera_fb_get();
  if (!validFrame(f)) {
    if (f) esp_camera_fb_return(f);
    server.send(503,"text/plain","Unexpected frame format or size");
    return;
  }
  const char header[]="P5\n320 240\n255\n";
  server.sendHeader("Cache-Control","no-store");
  server.setContentLength(sizeof(header)-1+f->len);
  server.send(200,"image/x-portable-graymap","");
  server.sendContent(header,sizeof(header)-1);
  server.sendContent((const char*)f->buf,f->len);
  esp_camera_fb_return(f);
}

String sizeName(framesize_t size) {
  const auto &dimensions=resolution[size];
  return String(dimensions.width)+"x"+String(dimensions.height);
}

void handleResolutions() {
  if (!authorised()) return;
  String sizes="[";
  if (psramOK && maxJpegSize != FRAMESIZE_INVALID) {
    for (int mode=FRAMESIZE_96X96; mode<=maxJpegSize; ++mode) {
      if (mode != FRAMESIZE_96X96) sizes+=',';
      sizes+='"';
      sizes+=sizeName(static_cast<framesize_t>(mode));
      sizes+='"';
    }
  }
  sizes+=']';
  server.sendHeader("Cache-Control","no-store");
  server.send(200,"application/json",sizes);
}

framesize_t requestedJpegSize() {
  const String requested=server.hasArg("size") ? server.arg("size") : sizeName(DEFAULT_JPEG_SIZE);
  for (int mode=FRAMESIZE_96X96; mode<=maxJpegSize; ++mode) {
    const auto size=static_cast<framesize_t>(mode);
    if (requested == sizeName(size)) return size;
  }
  return FRAMESIZE_INVALID;
}

void handleCameraControl() {
  if (!authorised()) return;
  bool changed = false;
  bool reinit = server.hasArg("reinit") && server.arg("reinit") != "0";

  if (server.hasArg("reset") && server.arg("reset") != "0") {
    camTuning = CameraTuning{};
    reinit = true;
    changed = true;
  } else {
    if (server.hasArg("ae_level")) {
      camTuning.ae_level = static_cast<int8_t>(constrain(server.arg("ae_level").toInt(), -5, 5));
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("aec")) {
      camTuning.aec = server.arg("aec").toInt() ? 1 : 0;
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("aec2")) {
      camTuning.aec2 = server.arg("aec2").toInt() ? 1 : 0;
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("aec_value")) {
      camTuning.aec_value = static_cast<uint16_t>(constrain(server.arg("aec_value").toInt(), 0, 1200));
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("agc")) {
      camTuning.agc = server.arg("agc").toInt() ? 1 : 0;
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("agc_gain")) {
      camTuning.agc_gain = static_cast<uint8_t>(constrain(server.arg("agc_gain").toInt(), 0, 30));
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("gainceiling")) {
      camTuning.gainceiling = static_cast<uint8_t>(constrain(server.arg("gainceiling").toInt(), 0, 6));
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("brightness")) {
      camTuning.brightness = static_cast<int8_t>(constrain(server.arg("brightness").toInt(), -2, 2));
      camTuning.custom = true; changed = true;
    }
    if (server.hasArg("contrast")) {
      camTuning.contrast = static_cast<int8_t>(constrain(server.arg("contrast").toInt(), -2, 2));
      camTuning.custom = true; changed = true;
    }
  }

  if (server.hasArg("save") && server.arg("save") != "0") {
    saveCameraTuning();
  }

  if (reinit) {
    if (activeJpegSize != FRAMESIZE_INVALID) {
      framesize_t prev = activeJpegSize;
      cameraError = configureCamera(PIXFORMAT_JPEG, prev);
      cameraOK = (cameraError == ESP_OK);
    } else {
      startCamera();
    }
  } else if (changed && cameraInitialized) {
    applyCameraTuning();
    // Flush 2 frames so auto-exposure registers settle immediately.
    for (int i = 0; i < 2; ++i) {
      camera_fb_t *f = esp_camera_fb_get();
      if (f) esp_camera_fb_return(f);
    }
  }

  server.sendHeader("Cache-Control","no-store");
  server.send(200,"application/json",statusJson());
}

void handleJpegCapture() {
  if (!authorised()) return;
  if (!psramOK || maxJpegSize == FRAMESIZE_INVALID) {
    server.send(503,"text/plain","JPEG capture unavailable");
    return;
  }
  const auto size=requestedJpegSize();
  if (size == FRAMESIZE_INVALID) {
    server.send(400,"text/plain","Unsupported JPEG resolution; see /resolutions");
    return;
  }

  const bool changed=size != activeJpegSize;
  if (changed) cameraError=configureCamera(PIXFORMAT_JPEG,size);
  if (cameraError != ESP_OK) {
    startCamera();
    server.send(503,"text/plain","JPEG camera initialization failed");
    return;
  }

  // Discard stale frames and allow more time for auto-exposure after a switch.
  for (int i=0; i<(changed ? 3 : 1); ++i) {
    camera_fb_t *warmup=esp_camera_fb_get();
    if (warmup) esp_camera_fb_return(warmup);
  }
  camera_fb_t *frame=esp_camera_fb_get();
  const auto &dimensions=resolution[size];
  cameraOK=frame && frame->format == PIXFORMAT_JPEG && frame->width == dimensions.width &&
    frame->height == dimensions.height && frame->len > 4;
  if (cameraOK) {
    server.sendHeader("Cache-Control","no-store");
    server.setContentLength(frame->len);
    server.send(200,"image/jpeg","");
    server.sendContent(reinterpret_cast<const char *>(frame->buf),frame->len);
  } else {
    server.send(503,"text/plain","Could not capture a JPEG frame at this resolution");
  }
  if (frame) esp_camera_fb_return(frame);
  if (!cameraOK) startCamera();
}

void handleOtaUpload() {
  HTTPUpload &upload = server.upload();

  if (upload.status == UPLOAD_FILE_START) {
    otaAuthorized = checkAuthHeader();
    otaInProgress = false;
    otaSucceeded = false;
    otaExpectedSize = UPDATE_SIZE_UNKNOWN;
    otaBytesWritten = 0;
    otaErrorMsg = "";

    if (!otaAuthorized) return;

    const esp_partition_t *nextPart = esp_ota_get_next_update_partition(nullptr);
    if (!nextPart) {
      otaErrorMsg = "No OTA partition available";
      return;
    }

    String sizeHdr = server.header("X-Firmware-Size");
    if (sizeHdr.length() > 0) {
      unsigned long parsed = strtoul(sizeHdr.c_str(), nullptr, 10);
      if (parsed == 0 || parsed > nextPart->size) {
        otaErrorMsg = "Invalid X-Firmware-Size for OTA partition";
        return;
      }
      otaExpectedSize = static_cast<size_t>(parsed);
    }

    String md5Hdr = server.header("X-Firmware-MD5");
    if (md5Hdr.length() > 0) {
      if (md5Hdr.length() != 32) {
        otaErrorMsg = "Invalid X-Firmware-MD5 length";
        return;
      }
      Update.setMD5(md5Hdr.c_str());
    }

    // Pause camera DMA while writing flash so SPI flash writes stay clean.
    if (cameraInitialized) {
      esp_camera_deinit();
      cameraInitialized = false;
      activeJpegSize = FRAMESIZE_INVALID;
    }
    cameraOK = false;

    Serial.printf("OTA start: file=%s target=%s expected=%u\n",
                  upload.filename.c_str(), nextPart->label, unsigned(otaExpectedSize));
    if (!Update.begin(otaExpectedSize, U_FLASH)) {
      otaErrorMsg = String("Update.begin failed: ") + Update.errorString();
      Serial.println(otaErrorMsg);
      return;
    }
    otaInProgress = true;
  } else if (upload.status == UPLOAD_FILE_WRITE) {
    if (!otaAuthorized || !otaInProgress) return;
    size_t written = Update.write(upload.buf, upload.currentSize);
    if (written != upload.currentSize) {
      otaErrorMsg = String("Update.write failed: ") + Update.errorString();
      Serial.println(otaErrorMsg);
      Update.abort();
      otaInProgress = false;
      return;
    }
    otaBytesWritten += written;
  } else if (upload.status == UPLOAD_FILE_END) {
    if (!otaAuthorized || !otaInProgress) return;
    const bool allowRemaining = (otaExpectedSize == UPDATE_SIZE_UNKNOWN);
    if (Update.end(allowRemaining)) {
      otaSucceeded = true;
      Serial.printf("OTA success: %u bytes written, reboot scheduled\n", unsigned(otaBytesWritten));
    } else {
      otaErrorMsg = String("Update.end failed: ") + Update.errorString();
      Serial.println(otaErrorMsg);
    }
    otaInProgress = false;
  } else if (upload.status == UPLOAD_FILE_ABORTED) {
    if (otaInProgress) {
      Update.abort();
      otaInProgress = false;
    }
    otaErrorMsg = "OTA upload aborted";
    Serial.println(otaErrorMsg);
  }
}

void handleOtaDone() {
  if (!checkAuthHeader()) {
    server.send(401, "text/plain", "Unauthorised");
    return;
  }
  const bool ok = otaAuthorized && otaSucceeded;
  const size_t bytes = otaBytesWritten;
  String msg = otaErrorMsg;
  otaAuthorized = false;
  otaSucceeded = false;
  otaBytesWritten = 0;
  otaExpectedSize = UPDATE_SIZE_UNKNOWN;
  otaErrorMsg = "";

  server.sendHeader("Cache-Control", "no-store");
  if (ok) {
    const esp_partition_t *bootPart = esp_ota_get_boot_partition();
    char out[256];
    snprintf(out, sizeof(out),
      "{\"ok\":true,\"bytes\":%u,\"next_partition\":\"%s\",\"restarting\":true}",
      unsigned(bytes), bootPart ? bootPart->label : "unknown");
    server.send(200, "application/json", out);
    restartAt = millis() + 800;
  } else {
    if (!cameraInitialized) startCamera();
    if (!msg.length()) msg = "OTA failed or missing firmware file";
    msg.replace("\"", "'");
    server.send(500, "application/json", String("{\"ok\":false,\"error\":\"") + msg + "\"}");
  }
}

void handleReboot() {
  if (!authorised()) return;
  server.sendHeader("Cache-Control", "no-store");
  server.send(200, "application/json", "{\"ok\":true,\"restarting\":true}");
  restartAt = millis() + 500;
}

bool saveWiFi(const String &ssid,const String &password) {
  if (ssid.isEmpty() || ssid.length()>32 || password.length()>63) return false;
  if (!prefs.begin("scale_wifi",false)) return false;
  prefs.putString("ssid",ssid); prefs.putString("password",password);
  bool ok=prefs.getString("ssid")==ssid && prefs.getString("password")==password;
  prefs.end();
  return ok;
}
void startAP() {
  if (apActive) return;
  WiFi.mode(WIFI_AP_STA);
  apActive=WiFi.softAP(CAMERA_HOST "-setup",CAMERA_AP_PASSWORD);
  if (apActive) Serial.printf("Setup AP: %s at %s\n",CAMERA_HOST "-setup",WiFi.softAPIP().toString().c_str());
}
void configureRoutes() {
  const char *headers[]={"Authorization","X-Firmware-MD5","X-Firmware-Size"};
  server.collectHeaders(headers,3);
  server.on("/status",HTTP_GET,[](){
    if (authorised()) { server.sendHeader("Cache-Control","no-store"); server.send(200,"application/json",statusJson()); }
  });
  server.on("/capture.pgm",HTTP_GET,handleCapture);
  server.on("/capture.jpg",HTTP_GET,handleJpegCapture);
  server.on("/resolutions",HTTP_GET,handleResolutions);
  server.on("/camera",HTTP_GET,handleCameraControl);
  server.on("/camera",HTTP_POST,handleCameraControl);
  server.on("/ota",HTTP_POST,handleOtaDone,handleOtaUpload);
  server.on("/reboot",HTTP_POST,handleReboot);
#if SCALE_TRIAL_BUILD
  server.on("/trial",HTTP_GET,[]() {
    if (authorised()) server.send(200,"application/json",trialStatus());
  });
  server.on("/trial",HTTP_POST,[]() {
    if (!authorised()) return;
    if (server.hasArg("selftest")) {
      server.send(200,"application/json",trialSelfTest());
    } else if (server.hasArg("capture")) {
      bool saved = trialCaptureOnce();
      server.send(saved ? 200 : 503,"application/json",trialStatus());
    } else if (server.arg("enable") == "0" || server.arg("enable") == "1") {
      bool ok = trialSetEnabled(server.arg("enable") == "1");
      server.send(ok ? 200 : 409,"application/json",trialStatus());
    } else {
      server.send(400,"application/json","{\"error\":\"Use selftest, capture, or enable=0|1\"}");
    }
  });
#endif
  server.on("/",HTTP_GET,[]() {
    if (!onSetupAP()) { server.send(404,"text/plain","Not found"); return; }
    server.sendHeader("Cache-Control","no-store");
    server.send(200,"text/html",
      "<!doctype html><html><meta charset='utf-8'><meta name='viewport' content='width=device-width'>"
      "<h2>Scale camera Wi-Fi setup</h2><form method='post' action='/setup'>"
      "<p>2.4 GHz Wi-Fi name<br><input name='ssid' maxlength='32' required></p>"
      "<p>Password<br><input name='password' type='password' maxlength='63'></p>"
      "<button>Save and restart</button></form></html>");
  });
  server.on("/setup",HTTP_POST,[]() {
    if (!onSetupAP()) { server.send(403,"text/plain","Setup AP only"); return; }
    if (!saveWiFi(server.arg("ssid"),server.arg("password"))) {
      server.send(400,"text/plain","Invalid Wi-Fi settings"); return;
    }
    server.send(200,"text/plain","Saved. Camera will restart. Reconnect to your home Wi-Fi.");
    restartAt=millis()+1500;
  });
  server.onNotFound([](){server.send(404,"text/plain","Not found");});
  server.begin();
}
void serialCommand(const String &line) {
  if (line=="STATUS") { Serial.println(statusJson()); return; }
  if (line.startsWith("WIFI\t")) {
    int split=line.indexOf('\t',5);
    if (split>5 && saveWiFi(line.substring(5,split),line.substring(split+1))) {
      Serial.println("Wi-Fi settings saved; restarting"); restartAt=millis()+1000;
    } else Serial.println("Invalid Wi-Fi settings");
  }
}
void setup() {
  Serial.begin(115200);
  delay(1000);
  loadCameraTuning();
  psramOK=psramFound() && psramTest();
  startCamera();
  Serial.println(statusJson());
  WiFi.persistent(false);
  WiFi.mode(WIFI_STA);
  WiFi.setHostname(CAMERA_HOST);
  WiFi.setAutoReconnect(true);
  String ssid,password;
  if (prefs.begin("scale_wifi",true)) {
    ssid=prefs.getString("ssid",""); password=prefs.getString("password","");
    prefs.end();
  }
  if (!ssid.isEmpty()) WiFi.begin(ssid.c_str(),password.c_str());
  else startAP();
  configureRoutes();
#if SCALE_TRIAL_BUILD
  trialInit();
#endif
}
void loop() {
  server.handleClient();
  while (Serial.available()) {
    char ch=(char)Serial.read();
    if (ch=='\n') { serialCommand(serialLine); serialLine=""; }
    else if (ch!='\r' && serialLine.length()<120) serialLine+=ch;
  }
  if (restartAt && (int32_t)(millis()-restartAt)>=0) ESP.restart();
  if (WiFi.status()==WL_CONNECTED) {
    disconnectedAt=0;
    if (!otaAppConfirmed) {
      esp_ota_mark_app_valid_cancel_rollback();
      otaAppConfirmed=true;
    }
    if (apActive) { WiFi.softAPdisconnect(true); WiFi.mode(WIFI_STA); apActive=false; }
    if (!mdnsActive) {
      mdnsActive=MDNS.begin(CAMERA_HOST);
      if (mdnsActive) MDNS.addService("http","tcp",80);
      Serial.println(statusJson());
    }
  } else {
    if (mdnsActive) { MDNS.end(); mdnsActive=false; }
    if (!disconnectedAt) disconnectedAt=millis();
    if (millis()-disconnectedAt>30000) startAP();
  }
#if SCALE_TRIAL_BUILD
  trialTick(otaInProgress || restartAt != 0);
#endif
  delay(5);
}
