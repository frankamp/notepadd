package io.github.frankamp.notepadd.mic;

import android.Manifest;
import android.app.Activity;
import android.content.pm.PackageManager;
import android.os.Bundle;
import android.os.SystemClock;
import android.util.Log;
import android.view.MotionEvent;
import android.view.View;
import android.view.WindowManager;
import android.webkit.JavascriptInterface;
import android.webkit.PermissionRequest;
import android.webkit.WebChromeClient;
import android.webkit.WebView;
import android.widget.FrameLayout;
import android.widget.TextView;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/** Tap the screen: the touch gives the time, the sound of the tap goes through the page, through native code, or both. */
public class MainActivity extends Activity {
    static { System.loadLibrary("mic"); }

    static native String open();
    static native void close();
    static native double last();

    private static final int TAPS = 10;
    private static final String[] PARTS = {"page", "native", "both"};
    private TextView text;
    private WebView web;
    private int part = -1, missed;
    private boolean listening;
    private volatile double page;
    private final List<List<Double>> web_ = new ArrayList<>(), native_ = new ArrayList<>();
    private String notes = "";

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        web = new WebView(this);
        web.getSettings().setJavaScriptEnabled(true);
        web.getSettings().setMediaPlaybackRequiresUserGesture(false);
        web.addJavascriptInterface(this, "Phone");
        web.setWebChromeClient(new WebChromeClient() {
            @Override public void onPermissionRequest(PermissionRequest r) { r.grant(new String[]{PermissionRequest.RESOURCE_AUDIO_CAPTURE}); }
        });
        text = new TextView(this);
        text.setTextSize(24);
        text.setTextColor(0xFF151314);
        text.setBackgroundColor(0xFFFFFFFF);
        text.setPadding(60, 60, 60, 60);
        text.setSoundEffectsEnabled(false);
        text.setOnTouchListener(this::touched);
        FrameLayout f = new FrameLayout(this);
        f.addView(web);
        f.addView(text);
        f.setFitsSystemWindows(true);
        f.setBackgroundColor(0xFFFFFFFF);
        setContentView(f);
        try {
            web.loadDataWithBaseURL("https://appassets.androidplatform.net/", new String(getAssets().open("page.html").readAllBytes(), StandardCharsets.UTF_8), "text/html", "utf-8", null);
        } catch (IOException e) {
            text.setText("Could not start: " + e);
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) text.postDelayed(this::next, 1000);
        else { text.setText("Please allow the microphone. Nothing is kept."); requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, 1); }
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] names, int[] answers) {
        if (answers.length > 0 && answers[0] == PackageManager.PERMISSION_GRANTED) next();
        else text.setText("Without the microphone there is nothing to measure. You can close this.");
    }

    private void next() {
        listening = false;
        web.evaluateJavascript("stop()", null);
        close();
        if (++part == PARTS.length) { finishUp(); return; }
        web_.add(new ArrayList<>());
        native_.add(new ArrayList<>());
        text.setText("Getting ready…");
        text.postDelayed(() -> {
            if (part != 0) notes += PARTS[part] + ": " + open() + "\n";
            if (part != 1) web.evaluateJavascript("start()", null);
            else text.postDelayed(this::go, 1500);
        }, 400);
    }

    @JavascriptInterface public void knock() { page = now(); }

    @JavascriptInterface public void ready(String how) {
        runOnUiThread(() -> {
            notes += PARTS[part] + ": " + how + "\n";
            if (how.contains("failed")) { text.setText(how); Log.i("mic", how); return; }
            text.postDelayed(this::go, 1500);
        });
    }

    private void go() { listening = true; show(); }

    private void show() {
        int n = Math.max(web_.get(part).size(), native_.get(part).size());
        text.setText("Part " + (part + 1) + " of 3\n\nTap here with a fingernail, once a second.\n\n" + (TAPS - n) + " to go" + (missed > 0 ? "\n\nIf the number does not move, tap harder." : "") + "\n\nNothing is kept, nothing is played.");
    }

    private boolean touched(View v, MotionEvent e) {
        if (e.getActionMasked() != MotionEvent.ACTION_DOWN || !listening) return true;
        double at = e.getEventTimeNanos() / 1e6;
        listening = false; // one tap at a time
        text.postDelayed(() -> {
            double w = page - at, n = last() - at; // the sound of the tap may be a touch earlier than the touch
            boolean okW = w > -40 && w < 450, okN = n > -40 && n < 450;
            boolean ok = part == 0 ? okW : part == 1 ? okN : okW && okN;
            if (ok) { if (part != 1) web_.get(part).add(w); if (part != 0) native_.get(part).add(n); }
            else missed++;
            listening = true;
            if (Math.max(web_.get(part).size(), native_.get(part).size()) >= TAPS) next(); else show();
        }, 500);
        return true;
    }

    private static double now() { return SystemClock.elapsedRealtimeNanos() / 1e6 - (SystemClock.elapsedRealtime() - SystemClock.uptimeMillis()); }

    private static String line(String what, List<Double> v) {
        if (v.isEmpty()) return "";
        List<Double> s = new ArrayList<>(v);
        Collections.sort(s);
        return String.format("%s: typical %.0f ms, from %.0f to %.0f\n", what, s.get(s.size() / 2), s.get(0), s.get(s.size() - 1));
    }

    private void finishUp() {
        StringBuilder b = new StringBuilder();
        for (int i = 0; i < 3; i++) b.append(line("Part " + (i + 1) + ", web page", web_.get(i))).append(line("Part " + (i + 1) + ", native", native_.get(i)));
        List<Double> gap = new ArrayList<>();
        for (int i = 0; i < web_.get(2).size(); i++) gap.add(web_.get(2).get(i) - native_.get(2).get(i));
        b.append(line("Same tap, page later than native by", gap));
        b.append("Taps not heard: ").append(missed).append("\n").append(notes);
        text.setText("Done. You can close this.\n\n" + b);
        text.setTextSize(17);
        try {
            Files.write(getFilesDir().toPath().resolve("result.txt"), (b + "" + web_ + native_).getBytes(StandardCharsets.UTF_8));
        } catch (IOException e) {
            Log.e("mic", "not saved", e);
        }
    }

    @Override
    protected void onStop() { super.onStop(); web.evaluateJavascript("stop()", null); close(); finish(); }
}
