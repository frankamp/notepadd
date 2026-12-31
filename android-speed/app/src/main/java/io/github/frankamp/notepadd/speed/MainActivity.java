package io.github.frankamp.notepadd.speed;

import android.app.Activity;
import android.os.Bundle;
import android.os.Process;
import android.util.Log;
import android.view.WindowManager;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.StandardCopyOption;
import java.util.Arrays;

/** Times the native note model on this phone. Extras: unit (cpu, gpu, tpu; several with commas), seconds, model (asset name). */
public class MainActivity extends Activity {
    static { System.loadLibrary("speed"); }

    static native String run(String model, String libs, String pcm, String want, int unit, int seconds);

    static native void stop(boolean now);

    private volatile int turn;
    private TextView text;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        setShowWhenLocked(true); // so the phone need not be unlocked for a test
        setTurnScreenOn(true);
        text = new TextView(this);
        text.setTextSize(15);
        text.setPadding(40, 160, 40, 160);
        ScrollView scroll = new ScrollView(this);
        scroll.addView(text);
        setContentView(scroll);
    }

    /** Starts over each time the app is opened: Android freezes it in the background, which would spoil the times. */
    @Override
    protected void onStart() {
        super.onStart();
        stop(false);
        int me = ++turn;
        text.setText("Timing the note model for about a minute. Please leave this open.\nNo sound, no microphone.\n");
        String units = extra("unit", "cpu,gpu"), model = extra("model", "network.tflite");
        int seconds = getIntent().getIntExtra("seconds", 25);
        new Thread(() -> { synchronized (MainActivity.class) { // one run at a time
            Process.setThreadPriority(Process.THREAD_PRIORITY_URGENT_AUDIO);
            for (String u : units.split(",")) {
                String out;
                if (me != turn) return;
                try {
                    out = run(copy(model), getApplicationInfo().nativeLibraryDir, copy("pcm.f32"), copy("want.f32"), 1 << Arrays.asList("cpu", "gpu", "tpu").indexOf(u), seconds);
                } catch (Exception e) {
                    out = "failed: " + e;
                }
                String line = u + ": " + out;
                if (me != turn) return;
                Log.i("speed", line);
                runOnUiThread(() -> text.append("\n" + line + "\n"));
            }
            Log.i("speed", "done");
            runOnUiThread(() -> text.append("\nDone. Thank you, you can close this.\n"));
        } }).start();
    }

    @Override
    protected void onStop() {
        super.onStop();
        turn++;
        stop(true);
    }

    private String extra(String key, String or) {
        String v = getIntent().getStringExtra(key);
        return v == null ? or : v;
    }

    private String copy(String asset) throws Exception {
        File f = new File(getFilesDir(), new File(asset).getName());
        try (InputStream in = getAssets().open(asset)) {
            Files.copy(in, f.toPath(), StandardCopyOption.REPLACE_EXISTING);
        }
        return f.getPath();
    }
}
