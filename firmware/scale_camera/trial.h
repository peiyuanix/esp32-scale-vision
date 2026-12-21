#pragma once
#include <Arduino.h>

#if __has_include("trial_assets.h")
#define SCALE_TRIAL_BUILD 1
void trialInit();
void trialTick(bool suspended);
String trialStatus();
String trialSelfTest();
bool trialSetEnabled(bool enabled);
bool trialCaptureOnce();
#else
#define SCALE_TRIAL_BUILD 0
#endif
