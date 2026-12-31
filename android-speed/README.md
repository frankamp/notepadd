# Native speed test

Not part of notepadd. From LiteRT 2.5.0 (https://storage.googleapis.com/litert/binaries/2.5.0/) it needs:

- `android_arm64/libLiteRt.so` and `libLiteRtClGlAccelerator.so` from `litert_prebuilts.zip`, in `app/src/main/jniLibs/arm64-v8a/`
- `litert_cc_sdk.zip`, unpacked anywhere, for the headers

In `app/src/main/assets/`: `network.tflite` from `ml/export_litert.py`, and `pcm.f32` and `want.f32` from `ml/native/reference.py`. Then, in `android/` with Java 17:

    ./gradlew -p ../android-speed -PlitertSdk=/path/to/litert_cc_sdk assembleDebug

Results are on the screen and in `adb logcat -s speed`.
