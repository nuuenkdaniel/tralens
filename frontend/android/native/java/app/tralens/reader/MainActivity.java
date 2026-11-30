package app.tralens.reader;

import android.app.DownloadManager;
import android.content.ActivityNotFoundException;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.res.Configuration;
import android.graphics.Canvas;
import android.graphics.Color;
import android.graphics.ColorFilter;
import android.graphics.Paint;
import android.graphics.PixelFormat;
import android.graphics.Rect;
import android.graphics.drawable.Drawable;
import com.getcapacitor.CapConfig;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.view.View;
import android.view.Window;
import androidx.activity.OnBackPressedCallback;
import androidx.core.graphics.ColorUtils;
import androidx.core.graphics.Insets;
import androidx.core.view.ViewCompat;
import androidx.core.view.WindowInsetsCompat;
import androidx.core.view.WindowCompat;
import androidx.core.view.WindowInsetsControllerCompat;
import android.webkit.CookieManager;
import android.webkit.WebResourceRequest;
import android.webkit.WebResourceResponse;
import android.webkit.WebView;
import com.getcapacitor.BridgeActivity;
import com.getcapacitor.BridgeWebViewClient;

public class MainActivity extends BridgeActivity {
    private String scheme, host;
    private int port;
    private final SystemBarBackground bars = new SystemBarBackground();

    private boolean isReaderOrigin(Uri uri) {
        return scheme.equals(uri.getScheme()) && host.equals(uri.getHost())
            && (uri.getPort() == -1 ? defaultPort() : uri.getPort()) == port;
    }

    private boolean isReaderApi(Uri uri) {
        return isReaderOrigin(uri) && uri.getPath() != null && uri.getPath().startsWith("/api/");
    }

    private int defaultPort() { return scheme.equals("https") ? 443 : 80; }

    @Override
    public void onCreate(Bundle state) {
        SharedPreferences prefs = getSharedPreferences("reader-server", MODE_PRIVATE);
        host = prefs.getString("host", "localhost");
        port = prefs.getInt("port", 7871);
        scheme = prefs.getString("scheme", "http");
        config = new CapConfig.Builder(this).setHostname(port == defaultPort() ? host : host + ":" + port)
            .setAndroidScheme(scheme).setLoggingEnabled(false).create();
        registerPlugin(ReaderConnection.class);
        registerPlugin(ReaderUploads.class);
        registerPlugin(ReaderDownloads.class);
        registerPlugin(PhoneSignIn.class);
        super.onCreate(state);
        getOnBackPressedDispatcher().addCallback(this, new OnBackPressedCallback(true) {
            @Override
            public void handleOnBackPressed() {
                bridge.getWebView().evaluateJavascript(
                    "dispatchEvent(new Event('tralens-back', {cancelable:true}))", result -> {
                        if ("false".equals(result)) return;
                        setEnabled(false);
                        getOnBackPressedDispatcher().onBackPressed();
                        setEnabled(true);
                    });
            }
        });
        // Keep the entire reader viewport inside the system bars and camera cutout.
        View content = findViewById(android.R.id.content);
        ViewCompat.setOnApplyWindowInsetsListener(content, (view, windowInsets) -> {
            Insets safe = windowInsets.getInsets(WindowInsetsCompat.Type.systemBars()
                | WindowInsetsCompat.Type.displayCutout() | WindowInsetsCompat.Type.ime());
            view.setPadding(safe.left, safe.top, safe.right, safe.bottom);
            measureNavigationBar();
            return windowInsets.inset(safe.left, safe.top, safe.right, safe.bottom);
        });
        // Match the system theme until the page reports its own colors.
        boolean night = (getResources().getConfiguration().uiMode & Configuration.UI_MODE_NIGHT_MASK)
            == Configuration.UI_MODE_NIGHT_YES;
        int initial = Color.parseColor(night ? "#0f1413" : "#f5f7f6");
        // The window, not the content view: after a server change the recreated activity is
        // laid out inside the system bars, so only the window background shows behind them.
        getWindow().setBackgroundDrawable(bars);
        appearance(initial, initial, false);
        ViewCompat.requestApplyInsets(content);
        // Capacitor serves the bundled reader. Let WebView send API requests,
        // including multipart bodies, to the selected same-origin backend.
        bridge.setWebViewClient(new BridgeWebViewClient(bridge) {
            @Override
            public void onPageFinished(WebView view, String url) {
                super.onPageFinished(view, url);
                // Login and logout both reload the reader.
                CookieManager.getInstance().flush();
                openTransfersIfRequested(view);
            }

            @Override
            public boolean shouldOverrideUrlLoading(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (request.isForMainFrame() && isReaderOrigin(uri) && "/privacy".equals(uri.getPath())) {
                    try {
                        startActivity(new Intent(Intent.ACTION_VIEW, uri));
                    } catch (ActivityNotFoundException ignored) { }
                    return true;
                }
                return super.shouldOverrideUrlLoading(view, request);
            }

            @Override
            public WebResourceResponse shouldInterceptRequest(WebView view, WebResourceRequest request) {
                Uri uri = request.getUrl();
                if (request.isForMainFrame() && !(isReaderOrigin(uri) &&
                        ("/".equals(uri.getPath()) || "/index.html".equals(uri.getPath())))) {
                    return new WebResourceResponse("text/plain", "UTF-8", null);
                }
                if (!request.isForMainFrame() && isReaderApi(uri)) return null;
                return super.shouldInterceptRequest(view, request);
            }
        });
    }

    /** Colors the areas behind the status and navigation bars, and optionally hides the bars. */
    void appearance(int top, int bottom, boolean immersive) {
        bars.colors(top, bottom);
        measureNavigationBar();
        Window window = getWindow();
        window.setStatusBarColor(top);
        window.setNavigationBarColor(bottom);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) window.setNavigationBarContrastEnforced(false);
        WindowInsetsControllerCompat controller = WindowCompat.getInsetsController(window, window.getDecorView());
        controller.setAppearanceLightStatusBars(ColorUtils.calculateLuminance(top) > 0.5);
        controller.setAppearanceLightNavigationBars(ColorUtils.calculateLuminance(bottom) > 0.5);
        controller.setSystemBarsBehavior(WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE);
        if (immersive) controller.hide(WindowInsetsCompat.Type.systemBars());
        else controller.show(WindowInsetsCompat.Type.systemBars());
    }

    private void measureNavigationBar() {
        WindowInsetsCompat insets = ViewCompat.getRootWindowInsets(getWindow().getDecorView());
        if (insets != null) bars.bottomHeight(insets.getInsets(WindowInsetsCompat.Type.systemBars()).bottom);
    }

    /** The status bar color fills the window; the navigation bar color covers the bottom inset. */
    private static final class SystemBarBackground extends Drawable {
        private final Paint paint = new Paint();
        private int top, bottom, bottomHeight;

        void colors(int top, int bottom) { this.top = top; this.bottom = bottom; invalidateSelf(); }
        void bottomHeight(int height) { bottomHeight = height; invalidateSelf(); }

        @Override public void draw(Canvas canvas) {
            Rect area = getBounds();
            paint.setColor(top);
            canvas.drawRect(area, paint);
            paint.setColor(bottom);
            canvas.drawRect(area.left, area.bottom - bottomHeight, area.right, area.bottom, paint);
        }

        @Override public void setAlpha(int alpha) { paint.setAlpha(alpha); }
        @Override public void setColorFilter(ColorFilter filter) { paint.setColorFilter(filter); }
        @Override public int getOpacity() { return PixelFormat.OPAQUE; }
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        if (bridge != null && bridge.getWebView().getProgress() == 100) openTransfersIfRequested(bridge.getWebView());
    }

    private void openTransfersIfRequested(WebView view) {
        String action = getIntent().getAction();
        if ("app.tralens.reader.QUEUE".equals(action) || "app.tralens.reader.DOWNLOADS".equals(action)) {
            getIntent().setAction(null);
            view.evaluateJavascript("app.tralens.reader.QUEUE".equals(action) ? "location.hash = 'queue'" : "location.hash = 'downloads'", null);
        }
    }

    @Override
    public void onPause() {
        super.onPause();
        CookieManager.getInstance().flush();
    }

    void download(String path, String ticket, String name) {
        if (!path.matches("/api/library/(books/[0-9a-f]{32}/(both|original|translated)\\.zip|pages/[0-9a-f]{32}/(original|translated))"))
            throw new IllegalArgumentException("Choose a reader download.");
        Uri uri = new Uri.Builder().scheme(scheme).encodedAuthority(host + ":" + port).path(path).build();
        String filename = name.replaceAll("[^\\p{L}\\p{N} ._-]", "_").replaceFirst("^[. ]+", "");
        if (filename.isEmpty()) filename = "page";
        // Keep names within Android's byte-based filesystem limit, retaining the extension.
        if (filename.getBytes(java.nio.charset.StandardCharsets.UTF_8).length > 240) {
            int dot = filename.lastIndexOf('.');
            String ext = dot >= 0 && filename.length() - dot <= 8 ? filename.substring(dot) : "";
            filename = filename.substring(0, filename.offsetByCodePoints(0, Math.min(56, filename.codePointCount(0, filename.length())))) + ext;
        }
        DownloadManager.Request request = new DownloadManager.Request(uri)
            .setTitle(filename)
            .addRequestHeader("X-Tralens-Download", ticket)
            .setNotificationVisibility(DownloadManager.Request.VISIBILITY_VISIBLE_NOTIFY_COMPLETED);
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q)
            request.setDestinationInExternalPublicDir(Environment.DIRECTORY_DOWNLOADS, filename);
        else
            request.setDestinationInExternalFilesDir(this, Environment.DIRECTORY_DOWNLOADS, filename);
        getSystemService(DownloadManager.class).enqueue(request);
    }
}
