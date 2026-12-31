package io.github.frankamp.notepadd;

import android.Manifest;
import android.app.Activity;
import android.content.Intent;
import android.content.pm.ApplicationInfo;
import android.content.pm.PackageManager;
import android.content.res.Configuration;
import android.graphics.Insets;
import android.media.AudioManager;
import android.net.Uri;
import android.os.Bundle;
import android.view.View;
import android.view.WindowInsets;
import android.view.WindowInsetsController;
import android.view.WindowManager;
import android.webkit.PermissionRequest;
import android.webkit.RenderProcessGoneDetail;
import android.webkit.WebChromeClient;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebSettings;
import android.webkit.WebView;
import android.webkit.WebViewClient;
import android.widget.FrameLayout;

import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/** Shows the pages from prototypes/, which are packed inside the app. */
public class MainActivity extends Activity {
    // A name Google reserves for pages inside apps. https, so the browser allows the microphone.
    private static final String HOST = "appassets.androidplatform.net";
    private static final String HOME = "https://" + HOST + "/trail.html";
    private static final int ASK_MIC = 1;
    static final int ASK_EARS = 2;
    private static final Map<String, String> TYPES = Map.of(
            "html", "text/html", "js", "text/javascript", "mjs", "text/javascript", "css", "text/css",
            "json", "application/json", "wasm", "application/wasm", "woff2", "font/woff2", "txt", "text/plain");

    private WebView web;
    private Ears ears;
    private PermissionRequest waiting;

    @Override
    protected void onCreate(Bundle saved) {
        super.onCreate(saved);
        getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON); // hands are on the instrument
        setVolumeControlStream(AudioManager.STREAM_MUSIC); // the volume buttons always change the app's sound, not the ringer
        WebView.setWebContentsDebuggingEnabled((getApplicationInfo().flags & ApplicationInfo.FLAG_DEBUGGABLE) != 0);
        web = new WebView(this);
        WebSettings s = web.getSettings();
        s.setJavaScriptEnabled(true);
        s.setDomStorageEnabled(true);
        s.setMediaPlaybackRequiresUserGesture(false);
        s.setAllowFileAccess(false);
        s.setAllowContentAccess(false);
        web.setWebViewClient(new Pages());
        web.setWebChromeClient(new Permissions());
        ears = new Ears(this, web);
        web.addJavascriptInterface(ears, "Phone"); // only our own pages open here, everything else goes to the browser
        FrameLayout frame = new FrameLayout(this);
        frame.addView(web);
        frame.setOnApplyWindowInsetsListener((v, all) -> { // keep clear of the status bar, notch and gesture bar
            Insets i = all.getInsets(WindowInsets.Type.systemBars() | WindowInsets.Type.displayCutout());
            v.setPadding(i.left, i.top, i.right, i.bottom);
            return WindowInsets.CONSUMED;
        });
        setContentView(frame);
        edges();
        if (saved == null || web.restoreState(saved) == null) web.loadUrl(HOME);
    }

    /** The strips behind the clock and the gesture bar look like the page. */
    private void edges() {
        ((View) web.getParent()).setBackgroundColor(getColor(R.color.page));
        int dark = WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS | WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS;
        getWindow().getInsetsController().setSystemBarsAppearance(getResources().getBoolean(R.bool.light) ? dark : 0, dark);
    }

    @Override
    public void onConfigurationChanged(Configuration c) {
        super.onConfigurationChanged(c);
        edges();
    }

    private class Pages extends WebViewClient {
        @Override
        public WebResourceResponse shouldInterceptRequest(WebView v, WebResourceRequest r) {
            Uri u = r.getUrl();
            if (!HOST.equals(u.getHost())) return null;
            String path = u.getPath() == null ? "" : u.getPath().replaceFirst("^/", "");
            String type = TYPES.getOrDefault(path.substring(path.lastIndexOf('.') + 1), "application/octet-stream");
            try {
                return new WebResourceResponse(type, type.startsWith("text/") ? "utf-8" : null, getAssets().open(path));
            } catch (IOException e) {
                return new WebResourceResponse("text/plain", "utf-8", 404, "Not found", Map.of(), new ByteArrayInputStream(new byte[0]));
            }
        }

        @Override
        public boolean shouldOverrideUrlLoading(WebView v, WebResourceRequest r) {
            if (HOST.equals(r.getUrl().getHost())) return false;
            try {
                startActivity(new Intent(Intent.ACTION_VIEW, r.getUrl())); // outside links open in the browser
            } catch (android.content.ActivityNotFoundException ignored) {
            }
            return true;
        }

        @Override
        public boolean onRenderProcessGone(WebView v, RenderProcessGoneDetail d) {
            recreate();
            return true;
        }
    }

    private class Permissions extends WebChromeClient {
        @Override
        public void onPermissionRequest(PermissionRequest r) {
            if (!HOST.equals(r.getOrigin().getHost())) {
                r.deny();
                return;
            }
            boolean mic = List.of(r.getResources()).contains(PermissionRequest.RESOURCE_AUDIO_CAPTURE);
            if (!mic || checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED) {
                allow(r, mic);
                return;
            }
            if (waiting != null) waiting.deny();
            waiting = r;
            requestPermissions(new String[]{Manifest.permission.RECORD_AUDIO}, ASK_MIC);
        }

        @Override
        public void onPermissionRequestCanceled(PermissionRequest r) {
            if (r == waiting) waiting = null;
        }
    }

    /** Only ever the microphone and MIDI, never the camera. */
    private static void allow(PermissionRequest r, boolean mic) {
        List<String> ok = new ArrayList<>();
        for (String x : r.getResources())
            if (x.equals(PermissionRequest.RESOURCE_MIDI_SYSEX) || mic && x.equals(PermissionRequest.RESOURCE_AUDIO_CAPTURE)) ok.add(x);
        if (ok.isEmpty()) r.deny();
        else r.grant(ok.toArray(new String[0]));
    }

    @Override
    public void onRequestPermissionsResult(int code, String[] names, int[] answers) {
        boolean yes = answers.length > 0 && answers[0] == PackageManager.PERMISSION_GRANTED;
        if (code == ASK_EARS) ears.allowed(yes);
        if (code != ASK_MIC || waiting == null) return;
        if (yes) allow(waiting, true);
        else waiting.deny();
        waiting = null;
    }

    @Override
    protected void onSaveInstanceState(Bundle out) {
        super.onSaveInstanceState(out);
        web.saveState(out);
    }

    @Override
    public void onBackPressed() {
        // The first press closes the options sheet if it is open.
        web.evaluateJavascript("(() => { const s = document.querySelector('dialog[open]'); s?.close(); return !!s; })()", closed -> {
            if ("true".equals(closed)) return;
            if (web.canGoBack()) web.goBack();
            else super.onBackPressed();
        });
    }

    @Override
    protected void onStop() {
        super.onStop();
        ears.close(); // never listen from the background
    }

    @Override
    protected void onDestroy() {
        ((FrameLayout) web.getParent()).removeView(web);
        web.destroy();
        super.onDestroy();
    }
}
