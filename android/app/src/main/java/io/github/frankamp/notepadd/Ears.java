package io.github.frankamp.notepadd;

import android.Manifest;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.util.Base64;
import android.util.Log;
import android.webkit.JavascriptInterface;
import android.webkit.WebView;

import java.io.File;
import java.io.IOException;
import java.io.InputStream;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** The native microphone and note model (cpp/ear.cpp), offered to the pages as `Phone`. See M.phone in music.js. */
final class Ears {
    private static final boolean LOADED = load();
    private final MainActivity app;
    private final WebView web;
    private final ExecutorService work = Executors.newSingleThreadExecutor(); // opening takes a moment: never on the screen's thread
    private boolean piano;

    Ears(MainActivity app, WebView web) {
        this.app = app;
        this.web = web;
        if (LOADED) init();
    }

    private static boolean load() {
        try {
            System.loadLibrary("ear");
            return true;
        } catch (UnsatisfiedLinkError e) { // not a 64-bit phone: the pages use the browser's microphone instead
            Log.i("ear", "native listening is not available", e);
            return false;
        }
    }

    private native void init();
    private native String start(byte[] network, String test);
    private native void stop();
    private native void latest(short[] samples);

    @JavascriptInterface
    public boolean ready() {
        return LOADED;
    }

    /** Answers with M.phone.opened(problem), where an empty problem means it is listening. */
    @JavascriptInterface
    public void open(boolean forPiano) {
        app.runOnUiThread(() -> {
            piano = forPiano;
            if (app.checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) allowed(true);
            else app.requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, MainActivity.ASK_EARS);
        });
    }

    void allowed(boolean yes) {
        if (!yes) {
            run("M.phone.opened('denied')");
            return;
        }
        boolean forPiano = piano;
        work.execute(() -> {
            String problem;
            try (InputStream in = app.getAssets().open("network.tflite")) {
                File test = new File(app.getFilesDir(), "test.f32"); // debug builds can be given a recording to hear
                boolean pretend = (app.getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0 && test.exists();
                problem = start(forPiano ? in.readAllBytes() : null, pretend ? test.getPath() : null);
            } catch (IOException e) {
                problem = String.valueOf(e.getMessage());
            }
            run("M.phone.opened('" + problem.replaceAll("[^\\w .:()]", " ") + "')");
        });
    }

    @JavascriptInterface
    public void close() {
        if (LOADED) work.execute(this::stop);
    }

    /** The newest n samples at 48 kHz, 16 bits each, as base64. */
    @JavascriptInterface
    public String sound(int n) {
        short[] s = new short[Math.max(1, Math.min(n, 16384))];
        latest(s);
        ByteBuffer b = ByteBuffer.allocate(s.length * 2).order(ByteOrder.LITTLE_ENDIAN);
        b.asShortBuffer().put(s);
        return Base64.encodeToString(b.array(), Base64.NO_WRAP);
    }

    /** Called from native code when the model has news. */
    @SuppressWarnings("unused")
    private void heard(String json) {
        run("M.phone.heard(" + json + ")");
    }

    private void run(String js) {
        app.runOnUiThread(() -> { if (!app.isDestroyed()) web.evaluateJavascript(js, null); });
    }
}
