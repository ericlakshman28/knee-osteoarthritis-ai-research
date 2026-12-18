"""
Knee OA grader - offline launcher.

First run (needs internet, about 5-10 minutes): downloads the app and its 10 grading networks from the
Hugging Face Space, plus the knee-check model, into this folder.
Every run after that: starts the app with all internet access switched off, in its own native desktop
window (desktop_app.py: no browser and no web page). X-rays never leave this computer.
Options (the web version of the app instead):
  --assistant  turn on the online AI assistant (needs internet and HF_TOKEN set in the Terminal)
  --web      Chrome or Edge app window      --webview  pywebview window      --browser  a normal browser tab

Research prototype only - not a medical device.
"""
import os, subprocess, sys, time, urllib.request, webbrowser
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPACE_ID = "ericlakshman/knee-oa-kl-grading"
SPACE_DIR = HERE / "app_files"           # the app and its models, exactly as on the Space
CACHE = HERE / "model_cache"             # knee-check (CLIP) model
READY = HERE / "app_files" / ".offline_ready"
GATE_MODEL = "openai/clip-vit-base-patch32"
PORT = 7860
URL = f"http://127.0.0.1:{PORT}"


def say(msg):
    print(msg, flush=True)


def prepare():
    """One-off download. Runs in its own process so the offline switch below applies cleanly afterwards."""
    say("\nFirst run: downloading the app and models (about 1 GB). This happens only once.\n")
    code = f"""
import os
os.environ['HF_HOME'] = {str(CACHE)!r}
from huggingface_hub import snapshot_download
p = snapshot_download(repo_id={SPACE_ID!r}, repo_type='space', local_dir={str(SPACE_DIR)!r})
print('app and grading models saved to', p, flush=True)
from transformers import CLIPModel, CLIPProcessor
CLIPProcessor.from_pretrained({GATE_MODEL!r}); CLIPModel.from_pretrained({GATE_MODEL!r})
print('knee-check model saved', flush=True)
"""
    r = subprocess.run([sys.executable, "-c", code])
    if r.returncode != 0 or not (SPACE_DIR / "app.py").exists():
        say("\nThe download did not finish. Check the internet connection and run the launcher again.")
        sys.exit(1)
    READY.write_text("ok")
    say("\nDownload complete. From now on the app runs without internet.\n")


LOADING_HTML = """<html><body style="background:#0f172a;color:#e2e8f0;font-family:-apple-system,Segoe UI,sans-serif;
display:flex;align-items:center;justify-content:center;height:100vh;margin:0;flex-direction:column">
<h2 style="margin:0 0 12px">Knee OA grader</h2><p style="margin:0;color:#94a3b8">Loading the 10 grading networks (about a minute)&hellip;</p>
<p style="margin-top:24px;font-size:13px;color:#64748b">Research prototype &middot; runs offline on this computer</p></body></html>"""


def wait_until_ready(timeout=600):
    for _ in range(timeout):
        try:
            urllib.request.urlopen(URL, timeout=2)
            return True
        except Exception:
            time.sleep(1)
    return False


def find_app_engine():
    """A Chromium-based engine that can open the app as a standalone window (no tabs or address bar)."""
    import shutil
    cands = []
    if sys.platform == "darwin":
        cands = ["/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
                 os.path.expanduser("~/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
                 "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
                 "/Applications/Chromium.app/Contents/MacOS/Chromium"]
    elif sys.platform.startswith("win"):
        for base in [os.environ.get("PROGRAMFILES", ""), os.environ.get("PROGRAMFILES(X86)", ""), os.environ.get("LOCALAPPDATA", "")]:
            cands += [os.path.join(base, "Google", "Chrome", "Application", "chrome.exe"),
                      os.path.join(base, "Microsoft", "Edge", "Application", "msedge.exe")]
    else:
        cands = [shutil.which(n) or "" for n in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")]
    return next((c for c in cands if c and os.path.exists(c)), None)


def run_app_window(engine):
    """Opens the app in its own window and returns when the person closes it."""
    profile = HERE / ".app_window_profile"           # a separate profile, so it is its own window and process
    return subprocess.run([engine, f"--app={URL}", f"--user-data-dir={profile}", "--no-first-run",
                           "--no-default-browser-check", "--disable-extensions", "--window-size=1320,900"])


def has_tkinter():
    r = subprocess.run([sys.executable, "-c", "import tkinter, PIL.ImageTk"], capture_output=True)
    return r.returncode == 0


def main():
    if sys.version_info < (3, 10):
        say("This app needs Python 3.10 or newer. Install it from https://www.python.org/downloads/ and try again.")
        sys.exit(1)
    if not READY.exists():
        prepare()
    env = dict(os.environ)
    env.update(
        HF_HOME=str(CACHE),
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",      # no internet access from the app
        GRADIO_ANALYTICS_ENABLED="False",
        GRADIO_SERVER_NAME="127.0.0.1", GRADIO_SERVER_PORT=str(PORT),   # only this computer can open it
        KNEE_APP_MODELS=str(SPACE_DIR / "models"),
        KNEE_APP_SHARE="0",
    )
    if "--assistant" in sys.argv and env.get("HF_TOKEN"):
        env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")   # online only for the AI assistant's text
        say("AI assistant ON: only the result's numbers (never the X-ray) are sent to Hugging Face to write the text.")
    else:
        if "--assistant" in sys.argv:
            say("No HF_TOKEN found in this Terminal, so the AI assistant stays off (built-in answers are used).")
        env.pop("HF_TOKEN", None)          # the online AI assistant stays off; the app uses its built-in explanation
    web = any(a in sys.argv for a in ("--web", "--browser", "--webview"))
    if not web and has_tkinter():
        say("Starting the knee OA grader offline in its own desktop window (no browser)...")
        say("Loading the 10 grading networks takes about a minute. Close the window to stop the app.")
        subprocess.run([sys.executable, str(HERE / "desktop_app.py")], cwd=str(SPACE_DIR), env=env)
        say("The app has stopped.")
        return
    if not web:
        say("This Python has no desktop-window support (tkinter), so the app opens as a web page instead.")
    say("Starting the knee OA grader offline...")
    server = subprocess.Popen([sys.executable, str(SPACE_DIR / "app.py")], cwd=str(SPACE_DIR), env=env)
    try:
        engine = None if ("--browser" in sys.argv or "--webview" in sys.argv) else find_app_engine()
        try:
            import webview                       # pywebview: fallback desktop window
        except Exception:
            webview = None
        if engine:
            say("Loading the 10 grading networks (about a minute); the app window opens when it is ready...")
            if wait_until_ready():
                say("The app is open in its own window. Close the window to stop the app.")
                run_app_window(engine)
            else:
                say("The app did not start: see the messages above.")
        elif webview is not None and "--browser" not in sys.argv:
            try:
                webview.settings["ALLOW_DOWNLOADS"] = True     # so "Download PDF report" works in the window
            except Exception:
                pass
            win = webview.create_window("Knee OA grader (offline research prototype)", html=LOADING_HTML,
                                        width=1320, height=900, min_size=(900, 650))

            def load_when_ready():
                if wait_until_ready():
                    win.load_url(URL)
                else:
                    win.load_html("<h3 style='font-family:sans-serif'>The app did not start. "
                                  "See the Terminal window for the error.</h3>")
            say("The app opens in its own window. Close the window to stop the app.")
            webview.start(load_when_ready)       # returns when the window is closed
        else:
            if webview is None:
                say("(The desktop-window library is not installed, so the app opens in your browser instead.)")
            if wait_until_ready():
                webbrowser.open(URL)
                say(f"\nThe app is open in your browser at {URL}\n"
                    "Keep this window open while you use it. Press Ctrl+C to stop the app.\n")
            server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()
    say("The app has stopped.")


if __name__ == "__main__":
    main()
