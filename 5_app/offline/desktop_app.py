"""
Knee OA grader: native desktop window (no browser, no web page, no web engine).

It mirrors the Hugging Face Space and uses the Space's own code (app_files/app.py) for every step:
knee check, the 10-network ensemble, reliability rules, Grad-CAM, PDF report, plain-English text,
assistant answers, feedback, federated learning results and site calibration. Only the window is different.
Started by run_offline.py. Research prototype: not a medical device.
"""
import io, os, queue, re, shutil, sys, threading, traceback
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / ".matplotlib"))
import tkinter as tk
from tkinter import filedialog, messagebox, font as tkfont

HERE = Path(__file__).resolve().parent
APP_DIR = Path(os.environ.get("KNEE_APP_DIR", HERE / "app_files"))

BG, PANEL, CARD, LINE = "#0d1117", "#161b22", "#1c2128", "#30363d"
FG, MUTED, DIM, ACCENT = "#e6edf3", "#9da7b3", "#6e7681", "#388bfd"
LIGHT_COL = {"green": "#3fb950", "amber": "#f0a33a", "red": "#ff7b72"}
FONT, MONO = "Helvetica", "Menlo"
IS_MAC = sys.platform == "darwin"


# ---------------------------------------------------------------------------------------------- widgets
class FlatButton(tk.Label):
    """A button that looks the same on every system (macOS ignores colours on tk.Button)."""
    def __init__(self, parent, text, command, primary=False, small=False, **kw):
        self.bg = ACCENT if primary else "#21262d"
        self.hover = "#58a6ff" if primary else "#30363d"
        self.fg = "white" if primary else FG
        size = 15 if primary else (11 if small else 12)
        super().__init__(parent, text=text, bg=self.bg, fg=self.fg, cursor="hand2",
                         font=(FONT, size, "bold" if primary else "normal"),
                         padx=12 if small else 16, pady=10 if primary else (4 if small else 6), **kw)
        self.command, self.enabled = command, True
        self.bind("<Button-1>", lambda e: self.enabled and self.command())
        self.bind("<Enter>", lambda e: self.enabled and self.config(bg=self.hover))
        self.bind("<Leave>", lambda e: self.config(bg=self.bg if self.enabled else "#21262d"))

    def set_enabled(self, on):
        self.enabled = on
        self.config(bg=self.bg if on else "#21262d", fg=self.fg if on else DIM, cursor="hand2" if on else "arrow")


class MD(tk.Text):
    """Shows the app's Markdown (headings, bold, bullets, tables) as formatted text that grows to fit."""
    def __init__(self, parent, size=12, bg=None, colour=FG):
        bg = bg or parent["bg"]
        super().__init__(parent, bg=bg, fg=colour, relief="flat", borderwidth=0, highlightthickness=0, wrap="word",
                         font=(FONT, size), height=1, padx=0, pady=0, cursor="arrow", spacing1=1, spacing3=1)
        self.tag_config("b", font=(FONT, size, "bold"))
        self.tag_config("h2", font=(FONT, size + 6, "bold"), spacing1=6, spacing3=4)
        self.tag_config("h3", font=(FONT, size + 3, "bold"), spacing1=6, spacing3=3)
        self.tag_config("small", font=(FONT, size - 2), foreground=MUTED)
        self.tag_config("code", font=(MONO, size - 1), foreground="#79c0ff")
        self.tag_config("bullet", lmargin1=6, lmargin2=22)
        self.tag_config("row", lmargin1=6, lmargin2=22, spacing1=4, spacing3=4)
        self.bind("<Configure>", lambda e: self.after_idle(self.fit))
        self.config(state="disabled")

    def inline(self, text, tags=()):
        text = re.sub(r"(?<![\w*])\*(?!\s)([^*\n]+?)\*(?!\*)", r"\1", text)     # *italic* -> plain
        text = text.replace("&middot;", "·").replace("&hellip;", "…").replace("&nbsp;", " ")
        parts = re.split(r"(\*\*[^*]+\*\*|`[^`]+`)", text)
        for part in parts:
            if part.startswith("**") and part.endswith("**") and len(part) > 4:
                self.insert("end", part[2:-2], ("b",) + tags)
            elif part.startswith("`") and part.endswith("`") and len(part) > 2:
                self.insert("end", part[1:-1], ("code",) + tags)
            elif part:
                self.insert("end", part, tags)

    @staticmethod
    def logical_lines(md):
        """Joins wrapped source lines into paragraphs, as Markdown does. Returns (text, small) pairs; '' = paragraph gap."""
        out, in_sub, prev_hard = [], False, True
        for raw in md.replace("<br>", "  \n").split("\n"):
            opens, closes = "<sub>" in raw, "</sub>" in raw
            small = in_sub or opens
            in_sub = (in_sub or opens) and not closes
            text = re.sub(r"<[^>]+>", "", raw)
            s = text.strip()
            if not s:
                if out and out[-1][0] != "":
                    out.append(("", False))
                prev_hard = True
                continue
            starts_block = s.startswith(("#", "- ", "• ", "|")) or re.match(r"\d+\. ", s)
            if out and out[-1][0] and not prev_hard and not starts_block and not out[-1][0].lstrip().startswith(("#", "|")):
                out[-1] = (out[-1][0] + " " + s, out[-1][1] or small)
            else:
                out.append((s, small))
            prev_hard = text.endswith("  ") or s.startswith(("#", "|"))
        while out and out[-1][0] == "":
            out.pop()
        return out

    def set(self, md):
        self.config(state="normal")
        self.delete("1.0", "end")
        rows, first = [], True
        for s, small in self.logical_lines(md or ""):
            if s.startswith("|"):                                  # Markdown table -> one paragraph per row
                cells = [c.strip() for c in s.strip("|").split("|")]
                if not all(re.fullmatch(r":?-+:?", c) for c in cells if c):
                    rows.append(cells)
                continue
            if rows:
                self.table(rows); rows = []
            if not first:
                self.insert("end", "\n")
            first = False
            tags = ("small",) if small else ()
            if s.startswith("### "):
                self.inline(s[4:], ("h3",))
            elif s.startswith("## ") or s.startswith("# "):
                self.inline(s.split(" ", 1)[1], ("h2",))
            elif s.startswith(("- ", "• ")):
                self.inline("•  " + s[2:], ("bullet",) + tags)
            else:
                self.inline(s, tags)
        if rows:
            self.table(rows)
        self.config(state="disabled")
        self.after_idle(self.fit)

    def table(self, rows):
        head, body = rows[0], rows[1:] or rows
        for r in body:
            self.insert("end", "\n")
            self.inline(r[0] + "  ", ("row", "b"))
            for h, c in list(zip(head, r))[1:]:
                self.inline(c, ("row",))

    def fit(self):
        """Grow to show every line (measured in pixels, so headings and spacing are included)."""
        try:
            px = self.count("1.0", "end", "update", "ypixels")
            px = px[0] if isinstance(px, tuple) else px
            line = tkfont.Font(font=self["font"]).metrics("linespace")
            self.config(height=max(1, -(-(px or 0) // line)))
        except tk.TclError:
            pass


class Scroll(tk.Frame):
    """A tab page that scrolls when it is taller than the window."""
    def __init__(self, parent):
        super().__init__(parent, bg=BG)
        self.canvas = tk.Canvas(self, bg=BG, highlightthickness=0)
        bar = tk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = tk.Frame(self.canvas, bg=BG)
        win = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=bar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        bar.pack(side="right", fill="y")
        self.inner.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfigure(win, width=e.width))

    def wheel(self, units):
        if self.inner.winfo_height() > self.canvas.winfo_height():
            self.canvas.yview_scroll(units, "units")


class Section(tk.Frame):
    """A collapsible section, like the Space's accordions."""
    def __init__(self, parent, title, opened=False, bg=BG):
        super().__init__(parent, bg=bg)
        self.title, self.opened = title, opened
        self.head = tk.Label(self, bg=PANEL, fg=FG, font=(FONT, 12, "bold"), anchor="w", padx=12, pady=7, cursor="hand2",
                             highlightbackground=LINE, highlightthickness=1)
        self.head.pack(fill="x")
        self.head.bind("<Button-1>", lambda e: self.toggle())
        self.body = tk.Frame(self, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
        self.render()

    def render(self):
        self.head.config(text=("▾  " if self.opened else "▸  ") + self.title)
        if self.opened:
            self.body.pack(fill="x")
        else:
            self.body.pack_forget()

    def toggle(self):
        self.opened = not self.opened
        self.render()


class Tabs(tk.Frame):
    def __init__(self, parent, names, bg=BG, size=13, on_show=None):
        super().__init__(parent, bg=bg)
        self.bar = tk.Frame(self, bg=bg); self.bar.pack(fill="x")
        self.holder = tk.Frame(self, bg=bg); self.holder.pack(fill="both", expand=True)
        self.pages, self.labels, self.bgc, self.on_show, self.current = {}, {}, bg, on_show, None
        for n in names:
            lab = tk.Label(self.bar, text=n, bg=bg, fg=MUTED, font=(FONT, size), padx=14, pady=7, cursor="hand2")
            lab.pack(side="left"); lab.bind("<Button-1>", lambda e, n=n: self.show(n))
            self.labels[n] = lab
        tk.Frame(self, bg=LINE, height=1).place(in_=self.bar, relx=0, rely=1.0, relwidth=1, y=-1)

    def page(self, name, widget):
        self.pages[name] = widget
        return widget

    def show(self, name):
        for n, p in self.pages.items():
            p.pack_forget()
            self.labels[n].config(fg=MUTED, bg=self.bgc, font=self.labels[n]["font"])
        self.pages[name].pack(fill="both", expand=True)
        self.labels[name].config(fg=FG, bg=PANEL)
        self.current = name
        if self.on_show:
            self.on_show(name)


def fixed_box(parent, w, h=None):
    f = tk.Frame(parent, bg=BG, width=w, height=h or w, highlightbackground=LINE, highlightthickness=1)
    f.pack_propagate(False)
    return f


# ---------------------------------------------------------------------------------------------- the app
class App:
    def __init__(self, root):
        self.root, self.A = root, None
        self.q = queue.Queue()
        self.image = self.report = self.facts = self.site = self.zip_path = None
        self.history, self._photos, self.wrapped = [], {}, []
        root.title("Knee OA grader (offline research prototype)")
        root.configure(bg=BG)
        w, h = min(1360, root.winfo_screenwidth() - 40), min(920, root.winfo_screenheight() - 80)
        root.geometry(f"{w}x{h}+20+30")
        root.minsize(1100, 700)
        self.build_shell()
        threading.Thread(target=self.load_engine, daemon=True).start()
        root.after(100, self.poll)
        root.bind_all("<MouseWheel>", self.on_wheel)
        root.bind_all("<Button-4>", lambda e: self.on_wheel(e, -1))
        root.bind_all("<Button-5>", lambda e: self.on_wheel(e, 1))
        for k in ("<Command-v>", "<Control-v>"):
            root.bind_all(k, lambda e: None if isinstance(e.widget, tk.Entry) else self.paste())

    # ------------------------------------------------------------------ helpers
    def label(self, parent, text="", size=12, colour=FG, bold=False, wrap=0, **kw):
        return tk.Label(parent, text=text, fg=colour, bg=kw.pop("bg", parent["bg"]),
                        font=(FONT, size, "bold" if bold else "normal"), wraplength=wrap, justify="left", anchor="w", **kw)

    def picture(self, widget, img, w, h, key):
        from PIL import Image, ImageTk
        im = img.convert("RGB")
        k = min(w / im.width, h / im.height)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.LANCZOS)
        self._photos[key] = ImageTk.PhotoImage(im)
        widget.config(image=self._photos[key], text="")

    def figure(self, fig):
        from PIL import Image
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=100, facecolor=fig.get_facecolor())
        self.A.plt.close(fig)
        buf.seek(0)
        return Image.open(buf).convert("RGB")

    def on_wheel(self, e, units=None):
        if isinstance(e.widget, tk.Text) and e.widget is self.log:
            return
        if units is None:
            units = -int(e.delta) if IS_MAC else -int(e.delta / 120)
            if units == 0:
                units = -1 if e.delta > 0 else 1
        page = self.top.pages.get(self.top.current)
        if isinstance(page, Scroll):
            page.wheel(units)

    # ------------------------------------------------------------------ layout
    def build_shell(self):
        head = tk.Frame(self.root, bg=BG); head.pack(fill="x", padx=22, pady=(14, 4))
        self.label(head, "Knee Osteoarthritis X-ray Checker  ·  v2", 22, bold=True).pack(anchor="w")
        self.label(head, "An explainable AI that grades knee osteoarthritis on X-rays and explains the result in plain English.  "
                         "·  Research prototype, not a medical diagnosis.  ·  Desktop version: runs offline on this computer.",
                   12, MUTED, wrap=1250).pack(anchor="w")
        self.top = Tabs(self.root, ["Check an X-ray", "Federated learning", "Hospitals", "About"], size=14)
        self.top.pack(fill="both", expand=True, padx=12, pady=(6, 8))
        self.check = self.top.page("Check an X-ray", Scroll(self.top.holder))
        self.fl = self.top.page("Federated learning", Scroll(self.top.holder))
        self.hosp = self.top.page("Hospitals", Scroll(self.top.holder))
        self.about = self.top.page("About", Scroll(self.top.holder))
        self.build_check(self.check.inner)
        for page in (self.fl, self.hosp, self.about):
            self.label(page.inner, "Loading…", 13, MUTED).pack(anchor="w", padx=12, pady=12)
        self.top.show("Check an X-ray")

    def build_check(self, page):
        steps = tk.Frame(page, bg=BG); steps.pack(fill="x", padx=10, pady=(10, 6))
        for i, (a, b) in enumerate([("1. Upload", "a front-view X-ray of one knee"),
                                    ("2. Analyse", "the grade appears first, then the heatmap"),
                                    ("3. Read", "the result in plain English"),
                                    ("4. Ask", "questions in the Ask the AI tab")]):
            box = tk.Frame(steps, bg=PANEL, highlightbackground=LINE, highlightthickness=1)
            box.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))
            steps.columnconfigure(i, weight=1)
            self.label(box, a, 12, bold=True).pack(anchor="w", padx=10, pady=(8, 0))
            self.label(box, b, 11, MUTED).pack(anchor="w", padx=10, pady=(0, 8))
        priv = tk.Frame(page, bg=CARD, highlightbackground=LINE, highlightthickness=1); priv.pack(fill="x", padx=10, pady=(4, 10))
        self.priv = self.label(priv, "Privacy: in this desktop version the X-ray never leaves this computer and nothing is "
                                     "uploaded. Still crop or remove names, dates of birth and hospital numbers from images. "
                                     "This research prototype is not suitable for confidential patient data.", 11, "#c9d1d9", wrap=1200)
        self.priv.pack(anchor="w", padx=12, pady=8)

        cols = tk.Frame(page, bg=BG); cols.pack(fill="both", expand=True, padx=10)
        left = tk.Frame(cols, bg=BG, width=440); left.pack(side="left", fill="y", anchor="n")
        right = tk.Frame(cols, bg=BG); right.pack(side="left", fill="both", expand=True, padx=(16, 0), anchor="n")

        # ---- left column
        self.label(left, "Knee X-ray (one knee, front view)", 12, MUTED).pack(anchor="w")
        box = fixed_box(left, 430, 340); box.pack(pady=(4, 6))
        self.preview = tk.Label(box, bg=BG, fg=MUTED, font=(FONT, 12), cursor="hand2",
                                text="Click here or use Open X-ray…\n\nor copy an image and press "
                                     + ("Cmd+V" if IS_MAC else "Ctrl+V"))
        self.preview.pack(fill="both", expand=True)
        self.preview.bind("<Button-1>", lambda e: self.open_image())
        row = tk.Frame(left, bg=BG); row.pack(fill="x")
        FlatButton(row, "Open X-ray…", self.open_image).pack(side="left", fill="x", expand=True)
        FlatButton(row, "Paste", self.paste).pack(side="left", padx=(6, 0))
        self.go = FlatButton(left, "Analyse X-ray", self.analyse, primary=True)
        self.go.pack(fill="x", pady=(8, 0)); self.go.set_enabled(False)
        self.status = self.label(left, "Starting: loading the 10 grading networks…", 11, MUTED, wrap=430)
        self.status.pack(anchor="w", pady=(8, 6))

        tips = tk.Frame(left, bg=PANEL, highlightbackground=LINE, highlightthickness=1); tips.pack(fill="x", pady=(2, 8))
        self.label(tips, "Which image works best?", 12, bold=True).grid(row=0, column=0, columnspan=2, sticky="w", padx=10, pady=(8, 2))
        self.label(tips, "✓ Do\n• one knee, seen from the front\n• cropped around the joint\n• the original image file\n  (PNG or JPG) or a clear screenshot",
                   11, "#c9d1d9").grid(row=1, column=0, sticky="nw", padx=10, pady=(0, 8))
        self.label(tips, "✗ Avoid\n• both knees in one image\n• side views, MRI or CT scans\n• phone photos of a screen\n• names, dates or hospital numbers",
                   11, "#c9d1d9").grid(row=1, column=1, sticky="nw", padx=10, pady=(0, 8))

        self.examples = tk.Frame(left, bg=BG); self.examples.pack(fill="x")

        opts = Section(left, "Options"); opts.pack(fill="x", pady=(4, 8))
        ob = tk.Frame(opts.body, bg=PANEL); ob.pack(fill="x", padx=12, pady=10)
        self.label(ob, "Heatmap explains", 11, MUTED).grid(row=0, column=0, sticky="w")
        self.explain = tk.StringVar(value="Predicted grade")
        om = tk.OptionMenu(ob, self.explain, "Predicted grade", "KL0", "KL1", "KL2", "KL3", "KL4")
        om.config(bg=PANEL, fg="black" if IS_MAC else FG, highlightthickness=0, font=(FONT, 11))
        om.grid(row=0, column=1, sticky="w", padx=8)
        self.use_site = tk.BooleanVar(value=False)
        self.site_box = tk.Checkbutton(ob, text="Use site calibration (calibrate first on the Hospitals tab)",
                                       variable=self.use_site, state="disabled", **self.check_style())
        self.site_box.grid(row=1, column=0, columnspan=2, sticky="w", pady=(6, 0))
        self.skip_gate = tk.BooleanVar(value=False)
        tk.Checkbutton(ob, text="Skip the knee check (only if you are sure this is a knee X-ray)",
                       variable=self.skip_gate, **self.check_style()).grid(row=2, column=0, columnspan=2, sticky="w")

        self.label(left, "Where the AI looked (heatmap)", 12, MUTED).pack(anchor="w")
        hb = fixed_box(left, 430, 340); hb.pack(pady=(4, 6))
        self.heat = tk.Label(hb, bg=BG, fg=MUTED, font=(FONT, 12), text="The heatmap appears after an analysis.")
        self.heat.pack(fill="both", expand=True)
        self.heat_cap = MD(left, 11, colour="#c9d1d9"); self.heat_cap.pack(fill="x", pady=(0, 14))

        # ---- right column: result card
        card = tk.Frame(right, bg=PANEL, highlightbackground=LINE, highlightthickness=1); card.pack(fill="x")
        self.card = tk.Frame(card, bg=PANEL); self.card.pack(fill="x", padx=18, pady=16)
        self.k_small = self.label(self.card, "AI RESULT", 10, MUTED)
        self.k_title = self.label(self.card, "Your result will appear here.", 24, MUTED, bold=True)
        self.k_text = self.label(self.card, "", 13, FG, wrap=760)
        self.k_scale_note = self.label(self.card, "", 11, MUTED, wrap=760)
        self.k_scale = tk.Canvas(self.card, height=62, bg=PANEL, highlightthickness=0)
        self.k_scale_cap = self.label(self.card, "", 10, MUTED, wrap=760)
        self.k_conf = tk.Frame(self.card, bg=PANEL)
        self.k_dot = tk.Canvas(self.k_conf, width=22, height=22, bg=PANEL, highlightthickness=0)
        self.k_why = MD(self.k_conf, 12, bg=PANEL)
        self.k_gate = self.label(self.card, "", 11, "#ffd08a", wrap=760, bg="#3d2a00")
        self.k_foot = self.label(self.card, "This is a research tool, not a diagnosis. Please discuss any X-ray and symptoms "
                                            "with a doctor or physiotherapist.", 11, MUTED, wrap=760)
        self.wrapped += [self.k_text, self.k_scale_note, self.k_scale_cap, self.k_gate, self.k_foot]
        self.k_title.pack(anchor="w")
        card.bind("<Configure>", self.rewrap)

        gl = Section(right, "What do these words mean?"); gl.pack(fill="x", pady=(10, 0))
        self.gloss = MD(gl.body, 12, bg=PANEL); self.gloss.pack(fill="x", padx=14, pady=10)

        self.sub = Tabs(right, ["Meaning", "Ask the AI"], size=12); self.sub.pack(fill="x", pady=(12, 0))
        mean = self.sub.page("Meaning", tk.Frame(self.sub.holder, bg=PANEL, highlightbackground=LINE, highlightthickness=1))
        self.expl = MD(mean, 12, bg=PANEL); self.expl.pack(fill="x", padx=16, pady=(14, 6))
        self.expl.set("Your explanation will appear here after you analyse an X-ray.")
        self.fb = tk.Frame(mean, bg=PANEL); self.fb.pack(fill="x", padx=16, pady=(0, 14))

        ask = self.sub.page("Ask the AI", tk.Frame(self.sub.holder, bg=PANEL, highlightbackground=LINE, highlightthickness=1))
        self.ask_note = self.label(ask, "Ask anything about this result. The assistant only uses the result above and cannot "
                                        "give medical advice.", 11, MUTED, wrap=760)
        self.ask_note.pack(anchor="w", padx=14, pady=(12, 4)); self.wrapped.append(self.ask_note)
        self.log = tk.Text(ask, height=13, bg=BG, fg=FG, wrap="word", font=(FONT, 12), relief="flat",
                           highlightthickness=1, highlightbackground=LINE, padx=10, pady=8)
        self.log.pack(fill="x", padx=14)
        self.log.tag_config("you", foreground="#79c0ff", font=(FONT, 12, "bold"))
        self.log.tag_config("ai", foreground="#7ee787", font=(FONT, 12, "bold"))
        self.log.insert("end", "Ask a question about your result, or tap a suggestion below.")
        self.log.config(state="disabled")
        rate = tk.Frame(ask, bg=PANEL); rate.pack(fill="x", padx=14, pady=(6, 0))
        self.label(rate, "Rate the last answer:", 10, MUTED).pack(side="left")
        FlatButton(rate, "Helpful", lambda: self.rate_answer("up"), small=True).pack(side="left", padx=4)
        FlatButton(rate, "Not helpful", lambda: self.rate_answer("down"), small=True).pack(side="left")
        self.rate_msg = self.label(rate, "", 10, "#7ee787"); self.rate_msg.pack(side="left", padx=8)
        row = tk.Frame(ask, bg=PANEL); row.pack(fill="x", padx=14, pady=(8, 0))
        self.entry = tk.Entry(row, bg=BG, fg=FG, insertbackground=FG, font=(FONT, 13), relief="flat",
                              highlightthickness=1, highlightbackground=LINE)
        self.entry.pack(side="left", fill="x", expand=True, ipady=6)
        self.entry.bind("<Return>", lambda e: self.ask(self.entry.get()))
        FlatButton(row, "Send", lambda: self.ask(self.entry.get())).pack(side="left", padx=(8, 0))
        self.sugg = tk.Frame(ask, bg=PANEL); self.sugg.pack(fill="x", padx=14, pady=(8, 14))
        self.sub.show("Meaning")

        tech = Section(right, "Technical details (for clinicians and researchers)"); tech.pack(fill="x", pady=(12, 14))
        tb = tk.Frame(tech.body, bg=PANEL); tb.pack(fill="x", padx=14, pady=12)
        self.label(tb, "Grade probabilities. Brightest bar = the AI's grade · blue = grades still possible (90% prediction "
                       "set) · grey = unlikely.", 11, MUTED, wrap=760).pack(anchor="w")
        self.probs = tk.Label(tb, bg=PANEL, text="", fg=MUTED); self.probs.pack(anchor="w", pady=6)
        self.summary = MD(tb, 12, bg=PANEL); self.summary.pack(fill="x", pady=(4, 0))
        self.checks = MD(tb, 12, bg=PANEL); self.checks.pack(fill="x", pady=(8, 0))
        self.table = tk.Text(tb, height=7, bg=BG, fg=FG, font=(MONO, 12), relief="flat", highlightthickness=1,
                             highlightbackground=LINE, padx=10, pady=8)
        self.table.pack(fill="x", pady=(10, 0)); self.table.config(state="disabled")
        self.save_btn = FlatButton(tb, "Save PDF report…", self.save_report); self.save_btn.pack(anchor="w", pady=(10, 0))
        self.save_btn.set_enabled(False)

    def check_style(self):
        return dict(bg=PANEL, fg=FG, selectcolor=BG, activebackground=PANEL, activeforeground=FG,
                    disabledforeground=DIM, font=(FONT, 11), anchor="w", justify="left")

    def rewrap(self, e):
        for w in self.wrapped:
            w.config(wraplength=max(300, e.width - 50))

    # ------------------------------------------------------------------ background work
    def load_engine(self):
        try:
            sys.path.insert(0, str(APP_DIR))
            os.chdir(APP_DIR)
            import app as A                       # the Space's own code; importing it does not start a web server
            A.warm_up()
            self.q.put(("ready", A))
        except Exception:
            self.q.put(("fatal", traceback.format_exc()))

    def poll(self):
        try:
            while True:
                kind, data = self.q.get_nowait()
                getattr(self, "on_" + kind)(data)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def run(self, kind, fn, *args):
        def job():
            try:
                self.q.put((kind, fn(*args)))
            except Exception:
                self.q.put(("error", traceback.format_exc()))
        threading.Thread(target=job, daemon=True).start()

    def on_fatal(self, tb):
        print(tb, flush=True)
        self.status.config(text="The app could not start. See the Terminal window for details.", fg="#ff7b72")
        messagebox.showerror("Knee OA grader", "The app could not start.\n\n" + tb.strip().splitlines()[-1])

    def on_error(self, tb):
        print(tb, flush=True)
        last = tb.strip().splitlines()[-1]
        self.status.config(text="Something went wrong: " + last, fg="#ff7b72")
        self.cal_status.config(text="Something went wrong: " + last, fg="#ff7b72") if hasattr(self, "cal_status") else None
        self.go.set_enabled(self.image is not None)
        if hasattr(self, "cal_btn"):
            self.cal_btn.set_enabled(True)

    def on_ready(self, A):
        self.A = A
        self.status.config(text="Ready. Open a knee X-ray, then press Analyse X-ray.", fg="#7ee787")
        self.go.set_enabled(self.image is not None)
        self.gloss.set(A.GLOSSARY)
        for i, s in enumerate(A.SUGGESTIONS):
            FlatButton(self.sugg, s, lambda s=s: self.ask(s), small=True).grid(row=i // 2, column=i % 2, sticky="we",
                                                                               padx=(0, 6), pady=(0, 6))
        self.build_examples()
        self.build_fl(self.fl.inner)
        self.build_hospitals(self.hosp.inner)
        self.build_about(self.about.inner)

    # ------------------------------------------------------------------ image input
    def build_examples(self):
        files, credits = self.A.find_examples()
        if not files:
            return
        from PIL import Image
        self.label(self.examples, "No X-ray to hand? Try an example (click one, then Analyse)", 11, MUTED).pack(anchor="w")
        grid = tk.Frame(self.examples, bg=BG); grid.pack(anchor="w", pady=(4, 4))
        for i, f in enumerate(files[:8]):
            lab = tk.Label(grid, bg=BG, cursor="hand2", highlightbackground=LINE, highlightthickness=1)
            lab.grid(row=i // 4, column=i % 4, padx=(0, 6), pady=(0, 6))
            try:
                self.picture(lab, Image.open(f), 96, 96, f"ex{i}")
            except Exception:
                continue
            lab.bind("<Button-1>", lambda e, f=f: self.set_image(Image.open(f), Path(f).name))
        if credits:
            self.label(self.examples, re.sub(r"<[^>]+>", "", credits), 9, DIM, wrap=430).pack(anchor="w")

    def open_image(self):
        path = filedialog.askopenfilename(title="Choose a knee X-ray", filetypes=[
            ("Images", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("All files", "*.*")])
        if not path:
            return
        from PIL import Image
        try:
            img = Image.open(path); img.load()
        except Exception as e:
            messagebox.showerror("Knee OA grader", f"That file could not be opened as an image.\n\n{e}")
            return
        self.set_image(img, Path(path).name)

    def paste(self):
        try:
            from PIL import Image, ImageGrab
            got = ImageGrab.grabclipboard()
        except Exception:
            got = None
        if isinstance(got, list) and got:                 # copied files: use the first image
            try:
                from PIL import Image
                got = Image.open(got[0]); got.load()
            except Exception:
                got = None
        if got is None or not hasattr(got, "size"):
            self.status.config(text="There is no image on the clipboard. Copy an image first, or use Open X-ray….",
                               fg="#e3b341")
            return
        self.set_image(got, "pasted image")

    def set_image(self, img, name):
        self.image = img
        self.picture(self.preview, img, 428, 338, "preview")
        self.go.set_enabled(self.A is not None)
        if self.A is not None:
            self.status.config(text=f"Chosen: {name}. Press Analyse X-ray.", fg=MUTED)

    # ------------------------------------------------------------------ analyse (mirrors app.analyse and app.make_heatmap)
    def analyse(self):
        if self.A is None or self.image is None:
            return
        self.go.set_enabled(False); self.save_btn.set_enabled(False)
        self.report = None
        self.status.config(text="Analysing: the grade appears first, then the heatmap…", fg=MUTED)
        self.heat.config(image="", text="Drawing the heatmap…"); self._photos.pop("heat", None)
        self.heat_cap.set("")
        site = self.site if (self.use_site.get() and self.site) else None
        self.run("graded", self.grade, self.image.copy(), self.skip_gate.get(), site, self.explain.get())

    def grade(self, original, skip, site, explain):
        A = self.A
        nan = float("nan")
        gate = dict(status="skipped", p_knee=nan, best_label="(skipped)", scores={}) if skip else A.knee_check(original)
        if gate["status"] == "reject":
            return dict(reject=gate)
        A.load_models()
        gray = A.to_gray224(original)
        raw = A.ensemble_probs(A.prepare_xray(original))[0]
        res = A.reliability(raw, site)
        warn = A.image_checks(original, gray, res["entropy"])
        if gate["status"] == "warn":
            warn.append(f"The knee check is unsure that this is a knee X-ray ({gate['p_knee']:.0%}); "
                        f"it looks most like: {gate['best_label']}.")
        light = A.traffic_light(res, warn)
        target = res["main_grade"] if explain == "Predicted grade" else int(explain[-1])
        return dict(original=original, gray=gray, res=res, warn=warn, light=light, gate=gate, target=target,
                    chart=self.figure(A.prob_chart(res)))

    def on_graded(self, job):
        A = self.A
        if "reject" in job:
            return self.show_reject(job["reject"])
        res, light, gate, warn = job["res"], job["light"], job["gate"], job["warn"]
        self.show_card(res, light, gate)
        # technical details (same text as the Space)
        g = res["main_grade"]
        md = [f"## Main grade: KL{g}" + (" (site-calibrated)" if res["site_calibrated"] else ""), A.GRADE_TEXT[g],
              f"**Plausible range (90% prediction set):** {A.range_text(res['set_grades'])}",
              f"**Calibrated confidence:** {res['confidence']:.0%}  |  **Normalised entropy:** {res['entropy']:.2f} "
              "(0 = certain, 1 = uniform)"]
        if res["argmax_grade"] != g:
            md.append(f"**Most probable single grade:** KL{res['argmax_grade']} (the main grade uses the original ordinal decoder).")
        if 1 in res["set_grades"] and g != 1:
            note = f" (development KL1 recall {A.DEV_KL1_RECALL:.0%})" if A.DEV_KL1_RECALL is not None else ""
            md.append(f"**Early OA cannot be excluded:** KL1 is in the plausible range, and this decoder rarely outputs KL1{note}.")
        if gate["status"] not in ("skipped", "unavailable"):
            md.append(f"**Knee check:** {gate['p_knee']:.0%} knee X-ray (most likely: {gate['best_label']}).")
        self.summary.set("\n\n".join(md))
        self.checks.set(("### Image checks\n" + "\n".join(f"- {w}" for w in warn)) if warn else "### Image checks\nNo issues found.")
        lines = ["Grade  Ensemble probability  Temperature-calibrated  In prediction set"]
        for i in range(5):
            lines.append(f"KL{i}    {res['raw'][i]:>20.4f}  {res['calibrated'][i]:>22.4f}  "
                         f"{'yes' if i in res['set_grades'] else '':>17}")
        self.table.config(state="normal"); self.table.delete("1.0", "end")
        self.table.insert("end", "\n".join(lines)); self.table.config(state="disabled")
        self.picture(self.probs, job["chart"], 560, 290, "probs")
        # chat and explanation
        self.facts = A.result_facts(res, light, gate)
        self.history = []
        self.log.config(state="normal"); self.log.delete("1.0", "end")
        self.log.insert("end", "Ask a question about your result, or tap a suggestion below."); self.log.config(state="disabled")
        self.expl.set("Writing a plain-English explanation…")
        for w in self.fb.winfo_children():
            w.destroy()
        self.status.config(text="Grade ready. Drawing the heatmap…", fg=MUTED)
        self.sub.show("Meaning")
        self.run("heatmap", self.heatmap, job)
        self.run("explained", A.explain_result, self.facts)

    def heatmap(self, job):
        A = self.A
        over = A.overlay(job["gray"], A.gradcam(A.prepare_xray(job["original"]), job["target"]))
        report = A.make_report(job["gray"], over, job["res"], job["warn"], job["light"])
        return over, report, job["res"]

    def on_heatmap(self, data):
        over, report, res = data
        self.picture(self.heat, over, 428, 338, "heat")
        self.heat_cap.set(self.A.plain_heat_caption(res))
        self.report = report
        self.save_btn.set_enabled(True)
        self.status.config(text="Done. Read the result on the right; the PDF report is under Technical details.", fg="#7ee787")
        self.go.set_enabled(True)

    def on_explained(self, text):
        A = self.A
        if not A.LLM_STATUS.get("ok"):                     # offline: the Space's pre-written explanation
            text = A.template_explanation(self.facts) + ("\n\n<sub>Pre-written explanation: the generative AI assistant is "
                                                         "switched off in the offline desktop version.</sub>")
        self.expl.set(text)
        self.label(self.fb, "Was this result and explanation helpful?", 12, bold=True).pack(side="left")
        FlatButton(self.fb, "Helpful", lambda: self.rate_result("up"), small=True).pack(side="left", padx=(10, 4))
        FlatButton(self.fb, "Not helpful", lambda: self.rate_result("down"), small=True).pack(side="left")

    def show_card(self, res, light, gate):
        A = self.A
        g = res["main_grade"]; title, text = A.PLAIN[g]
        for w in self.card.winfo_children():
            w.pack_forget()
        self.k_small.config(text="AI RESULT"); self.k_small.pack(anchor="w")
        self.k_title.config(text=title, fg=A.TITLE_COLOURS[g]); self.k_title.pack(anchor="w", pady=(2, 4))
        self.k_text.config(text=text, fg=FG); self.k_text.pack(anchor="w")
        self.k_scale_note.config(text="The AI grades X-rays on the KL scale from 0 (healthy) to 4 (severe). Unfamiliar words "
                                      "are explained under What do these words mean?")
        self.k_scale_note.pack(anchor="w", pady=(6, 10))
        self.k_scale.pack(fill="x"); self.k_scale.update_idletasks()
        self.draw_scale(res)
        self.k_scale.bind("<Configure>", lambda e: self.draw_scale(res))
        self.k_scale_cap.config(text=f"Kellgren–Lawrence scale. ▼ = the AI's grade (KL{g}, {res['raw'][g]:.0%} likely). Bright "
                                     "boxes = grades that cannot be ruled out; the % shows how likely each one is.")
        self.k_scale_cap.pack(anchor="w", pady=(4, 10))
        cw, cwhy = A.conf_text(res, light)
        c = LIGHT_COL[light[0]]
        self.k_dot.delete("all"); self.k_dot.create_oval(3, 3, 19, 19, fill=c, outline="")
        self.k_dot.pack(side="left", anchor="n", pady=2)
        self.k_why.tag_config("conf", foreground=c, font=(FONT, 12, "bold"))
        self.k_why.config(state="normal"); self.k_why.delete("1.0", "end")
        self.k_why.insert("end", cw + ". ", ("conf",)); self.k_why.insert("end", cwhy)
        self.k_why.config(state="disabled"); self.k_why.after_idle(self.k_why.fit)
        self.k_why.pack(side="left", fill="x", expand=True, padx=(8, 0))
        self.k_conf.pack(fill="x")
        gate_note = ""
        if gate["status"] == "warn":
            gate_note = (f"This image only partly looks like a knee X-ray (knee check {gate['p_knee']:.0%}). "
                         "Make sure it shows a single knee from the front.")
        elif gate["status"] == "unavailable":
            gate_note = "The knee check is unavailable right now. Only use knee X-rays."
        if gate_note:
            self.k_gate.config(text="⚠  " + gate_note, padx=10, pady=6); self.k_gate.pack(anchor="w", fill="x", pady=(10, 0))
        self.k_foot.pack(anchor="w", pady=(12, 0))

    def draw_scale(self, res):
        A, c = self.A, self.k_scale
        c.delete("all")
        W = max(400, c.winfo_width()); gap = 4; w = (W - 4 * gap) / 5
        for i in range(5):
            x0 = i * (w + gap)
            on = i in res["set_grades"]; main = i == res["main_grade"]
            fill, text = (A.SCALE_COLOURS[i], A.SEG_TEXT[i]) if on else ("#21262d", "#8b949e")
            c.create_rectangle(x0 + 2, 2, x0 + w - 1, 60, fill=fill, outline="#f0f6fc" if main else LINE, width=3 if main else 1)
            c.create_text(x0 + w / 2, 22, text=("▼ " if main else "") + f"KL{i}", fill=text, font=(FONT, 13, "bold"))
            c.create_text(x0 + w / 2, 42, text=f"{A.PLAIN[i][0].split(' ')[0]} · {res['raw'][i]:.0%}", fill=text, font=(FONT, 10))

    def show_reject(self, gate):
        for w in self.card.winfo_children():
            w.pack_forget()
        self.k_title.config(text="This does not look like a knee X-ray", fg="#ff7b72"); self.k_title.pack(anchor="w")
        self.k_text.config(text=f"The image looks most like: {gate['best_label']} (knee check {gate['p_knee']:.0%}). The grading "
                                "model only works on X-rays of a single knee, so no grade is shown.\n\nTip: use a front-view "
                                "X-ray of one knee, cropped around the joint. If you are sure this is a knee X-ray, tick Skip "
                                "the knee check under Options and try again.", fg=FG)
        self.k_text.pack(anchor="w", pady=(6, 0))
        top5 = sorted(gate["scores"].items(), key=lambda kv: -kv[1])[:5]
        self.summary.set("### Knee check\n" + "\n".join(f"- {k}: {v:.1%}" for k, v in top5))
        self.checks.set(""); self.facts = None
        self.expl.set("No explanation: the image did not pass the knee check.")
        for w in self.fb.winfo_children():
            w.destroy()
        self.heat.config(image="", text="No heatmap: the image was not analysed.")
        self.status.config(text="Not analysed: the image did not pass the knee check.", fg="#e3b341")
        self.go.set_enabled(True)

    def save_report(self):
        if not self.report:
            return
        dest = filedialog.asksaveasfilename(title="Save the PDF report", defaultextension=".pdf",
                                            initialfile=Path(self.report).name, filetypes=[("PDF", "*.pdf")])
        if dest:
            shutil.copy(self.report, dest)
            self.status.config(text=f"Report saved: {Path(dest).name}", fg="#7ee787")

    # ------------------------------------------------------------------ feedback and chat (the Space's own functions)
    def rate_result(self, value):
        if not self.facts:
            return
        self.A.record_feedback("result", "explanation", value, self.facts)
        for w in self.fb.winfo_children():
            w.destroy()
        self.label(self.fb, "Thank you for your feedback!", 12, "#7ee787", bold=True).pack(side="left")

    def rate_answer(self, value):
        answers = [m for m in self.history if m["role"] == "assistant"]
        if not answers or not self.facts:
            return
        self.A.record_feedback("chat", answers[-1]["content"][:80], value, self.facts)
        self.rate_msg.config(text="Thank you!")

    def ask(self, question):
        question = (question or "").strip()
        if not question or self.A is None:
            return
        self.entry.delete(0, "end")
        self.sub.show("Ask the AI")
        self.rate_msg.config(text="")
        self.run("answered", self.A.chat, question, list(self.history), self.facts)

    def on_answered(self, out):
        _, history = out
        self.history = history
        self.log.config(state="normal"); self.log.delete("1.0", "end")
        for m in history:
            who = ("You: ", "you") if m["role"] == "user" else ("AI: ", "ai")
            self.log.insert("end", who[0], who[1])
            self.log.insert("end", re.sub(r"<[^>]+>", "", m["content"]).replace("**", "") + "\n\n")
        self.log.see("end"); self.log.config(state="disabled")

    # ------------------------------------------------------------------ federated learning tab
    def build_fl(self, page):
        A = self.A
        for w in page.winfo_children():
            w.destroy()
        p = tk.Frame(page, bg=BG); p.pack(fill="both", expand=True, padx=16, pady=12)
        head = MD(p, 13); head.pack(fill="x")
        head.set("## Training across hospitals without sharing X-rays\n\n" + A.FL_INTRO)
        self.fl_diagram(p)
        t = MD(p, 13); t.pack(fill="x", pady=(8, 0)); t.set("### Try it: how did the methods compare?")
        row = tk.Frame(p, bg=BG); row.pack(anchor="w", pady=6)
        self.label(row, "Scenario", 11, MUTED).pack(side="left")
        self.fl_scen = tk.StringVar(value=list(A.FL_SCENARIOS)[0])
        om = tk.OptionMenu(row, self.fl_scen, *A.FL_SCENARIOS, command=lambda _: self.fl_update())
        om.config(bg=BG, fg="black" if IS_MAC else FG, highlightthickness=0, font=(FONT, 11)); om.pack(side="left", padx=(6, 20))
        self.label(row, "Show", 11, MUTED).pack(side="left")
        self.fl_metric = tk.StringVar(value=list(A.FL_METRICS)[0])
        for m in A.FL_METRICS:
            tk.Radiobutton(row, text=m, value=m, variable=self.fl_metric, command=self.fl_update,
                           **self.check_style()).pack(side="left", padx=(6, 0))
        self.fl_plot = tk.Label(p, bg=BG); self.fl_plot.pack(anchor="w")
        self.fl_cap = MD(p, 12); self.fl_cap.pack(fill="x", pady=(4, 10))
        f = MD(p, 12); f.pack(fill="x"); f.set("### What I found\n" + A.FL_FINDINGS)
        self.fl_update()

    def fl_update(self):
        A = self.A
        self.picture(self.fl_plot, self.figure(A.fl_chart(self.fl_scen.get(), self.fl_metric.get())), 900, 290, "fl")
        self.fl_cap.set(A.fl_caption(self.fl_scen.get(), self.fl_metric.get()))

    def fl_diagram(self, parent):
        c = tk.Canvas(parent, width=760, height=290, bg=BG, highlightthickness=0); c.pack(anchor="w", pady=8)
        c.create_rectangle(290, 14, 470, 76, fill="#1f2a44", outline="#79b8ff", width=1.5)
        c.create_text(380, 38, text="Central server", fill=FG, font=(FONT, 14, "bold"))
        c.create_text(380, 60, text="combines updates", fill=MUTED, font=(FONT, 11))
        for n, x in zip(range(1, 5), (24, 210, 396, 582)):
            c.create_rectangle(x, 176, x + 160, 246, fill=PANEL, outline=LINE)
            c.create_text(x + 80, 196, text=f"Hospital {n}", fill=FG, font=(FONT, 13, "bold"))
            c.create_text(x + 80, 216, text="X-rays stay here", fill=MUTED, font=(FONT, 10))
            c.create_text(x + 80, 232, text="trains locally", fill=MUTED, font=(FONT, 10))
            c.create_line(x + 64, 174, 350 + (n - 2.5) * 14, 80, fill="#79b8ff", width=1.6, arrow="last")
            c.create_line(410 + (n - 2.5) * 14, 80, x + 98, 174, fill="#3fb950", width=1.6, dash=(5, 4), arrow="last")
        c.create_line(160, 270, 192, 270, fill="#79b8ff", width=2, arrow="last")
        c.create_text(200, 270, text="model updates (numbers only, no X-rays)", fill="#c9d1d9", font=(FONT, 11), anchor="w")
        c.create_line(500, 270, 532, 270, fill="#3fb950", width=2, dash=(5, 4), arrow="last")
        c.create_text(540, 270, text="improved shared model", fill="#c9d1d9", font=(FONT, 11), anchor="w")

    # ------------------------------------------------------------------ hospitals tab (site calibration)
    def build_hospitals(self, page):
        for w in page.winfo_children():
            w.destroy()
        p = tk.Frame(page, bg=BG); p.pack(fill="both", expand=True, padx=16, pady=12)
        intro = MD(p, 12); intro.pack(fill="x")
        intro.set("**This tab is for hospitals and researchers, not for checking your own X-ray.** It adapts the model to one "
                  "hospital using a small labelled sample, in the spirit of federated learning: the step runs inside the "
                  "hospital, so its images do not need to be shared. **In this desktop version the images never leave this "
                  "computer.** Our external study found that about half of the accuracy lost on a new dataset came from shifted "
                  "grade boundaries, and that 25-50 labelled images recovered it. Choose a **.zip** of labelled radiographs from "
                  "your site: either folders named `0`-`4` (or `KL0`-`KL4`), or images plus a CSV with columns "
                  "`filename, grade`. At least 30 images; 50-200 recommended.")
        row = tk.Frame(p, bg=BG); row.pack(anchor="w", pady=10)
        FlatButton(row, "Choose labelled radiographs (.zip)…", self.choose_zip).pack(side="left")
        self.zip_label = self.label(row, "No file chosen", 11, MUTED); self.zip_label.pack(side="left", padx=10)
        self.cal_btn = FlatButton(p, "Calibrate", self.calibrate, primary=True); self.cal_btn.pack(anchor="w")
        self.cal_btn.set_enabled(False)
        self.cal_status = self.label(p, "", 11, MUTED, wrap=900); self.cal_status.pack(anchor="w", pady=(8, 0))
        self.cal_msg = MD(p, 12); self.cal_msg.pack(fill="x", pady=(8, 0))
        self.label(p, "Before and after (cross-validated on your images)", 11, MUTED).pack(anchor="w", pady=(10, 2))
        self.cal_table = tk.Text(p, height=7, bg=PANEL, fg=FG, font=(MONO, 12), relief="flat", highlightthickness=1,
                                 highlightbackground=LINE, padx=10, pady=8)
        self.cal_table.pack(fill="x"); self.cal_table.config(state="disabled")

    def choose_zip(self):
        path = filedialog.askopenfilename(title="Choose a .zip of labelled radiographs", filetypes=[("Zip", "*.zip")])
        if path:
            self.zip_path = path
            self.zip_label.config(text=Path(path).name, fg=FG)
            self.cal_btn.set_enabled(True)

    def calibrate(self):
        if not self.zip_path:
            return
        self.cal_btn.set_enabled(False)
        self.cal_status.config(text="Reading the images…", fg=MUTED)
        self.run("calibrated", self.calibrate_work, self.zip_path)

    def calibrate_work(self, path):
        """The Space's calibrate(), with a progress message in this window instead of Gradio's progress bar."""
        import numpy as np, torch
        A = self.A
        A.load_models()
        imgs, y = A.read_labelled_zip(path)
        if len(y) < 30:
            raise ValueError(f"Found {len(y)} labelled images; at least 30 are needed (50 or more recommended).")
        if len(y) > 400:
            idx = np.random.default_rng(0).choice(len(y), 400, replace=False); imgs = [imgs[i] for i in idx]; y = y[idx]
        P = []
        for i in range(0, len(imgs), 16):
            self.q.put(("cal_progress", f"Grading your images: {min(i + 16, len(imgs))} of {len(imgs)}…"))
            P.append(A.ensemble_probs(torch.cat([A.prepare_xray(im) for im in imgs[i:i + 16]])))
        P = np.concatenate(P)
        self.q.put(("cal_progress", "Fitting the new grade boundaries and prediction-set threshold…"))
        before = A.summarise(y, A.decode_cuts(P, A.CUTS), A.aps_sets(P, A.QHAT))
        folds = np.random.default_rng(42).permutation(len(y)) % 5
        pred, sets = np.zeros(len(y), int), np.zeros((len(y), 5), bool)
        for f in range(5):
            tr, te = folds != f, folds == f
            pred[te] = A.decode_cuts(P[te], A.tune_cuts(P[tr], y[tr]))
            sets[te] = A.aps_sets(P[te], A.fit_qhat(P[tr], y[tr]))
        after = A.summarise(y, pred, sets)
        site = dict(cuts=A.tune_cuts(P, y).tolist(), qhat=A.fit_qhat(P, y), n=int(len(y)))
        dist = ", ".join(f"KL{g}: {int((y == g).sum())}" for g in range(5))
        return before, after, site, len(y), dist

    def on_cal_progress(self, text):
        self.cal_status.config(text=text, fg=MUTED)

    def on_calibrated(self, out):
        before, after, site, n, dist = out
        self.site = site
        fmt = lambda v: "n/a (no KL1)" if v != v else f"{float(v):.3f}"
        lines = [f"{'Metric':<16}{'Original model':>18}{'After site calibration':>26}"]
        for k in before:
            lines.append(f"{k.replace('_', ' '):<16}{fmt(before[k]):>18}{fmt(after[k]):>26}")
        self.cal_table.config(state="normal"); self.cal_table.delete("1.0", "end")
        self.cal_table.insert("end", "\n".join(lines)); self.cal_table.config(state="disabled")
        self.cal_msg.set(f"### Calibrated on {n} images ({dist})\n'After' values are cross-validated within your images (fitted "
                         "on four fifths, scored on the rest), so they are not inflated by testing on the calibration images. "
                         "**Use site calibration** is now ticked under Options on the Check an X-ray tab, so the new grade "
                         "boundaries and prediction-set threshold are applied. The networks themselves are not changed.")
        self.site_box.config(state="normal"); self.use_site.set(True)
        self.cal_status.config(text="Done.", fg="#7ee787")
        self.cal_btn.set_enabled(True)

    # ------------------------------------------------------------------ about tab
    def build_about(self, page):
        for w in page.winfo_children():
            w.destroy()
        m = MD(page, 12); m.pack(fill="x", padx=16, pady=12)
        m.set(self.A.about_md() + self.A.ABOUT_EXTRA + "\n### Desktop version\nThis window runs the same models and the same "
              "code as the online app, on this computer with internet access switched off. X-rays and calibration images "
              "never leave the computer. The generative AI assistant is switched off offline, so the app uses its "
              "pre-written explanations and answers.")


def main():
    root = tk.Tk()
    App(root)
    root.lift(); root.attributes("-topmost", True); root.after(600, lambda: root.attributes("-topmost", False))
    root.mainloop()


if __name__ == "__main__":
    main()
