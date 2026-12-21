"""Tkinter interface for the capacitive gesture classifier."""

from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import time
import tkinter as tk
from tkinter import filedialog, ttk

from get_capacitance import get_capacitance


def launch_gui(model, port, initial_csv, predict_gesture, read_csv_trials):
    root = tk.Tk()
    root.title("Capacitive Gesture Recognition")
    root.geometry("880x630")
    root.minsize(660, 520)
    root.configure(bg="#f1f4f5")

    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure("TFrame", background="#f1f4f5")
    style.configure("Card.TFrame", background="white")
    style.configure("TLabel", background="#f1f4f5", foreground="#465461", font=("Helvetica", 12))
    style.configure("Heading.TLabel", foreground="#152b34", font=("Helvetica", 23, "bold"))
    style.configure("Card.TLabel", background="white", foreground="#465461", font=("Helvetica", 12))
    style.configure("Result.TLabel", background="white", foreground="#123e42", font=("Helvetica", 36, "bold"))
    style.configure("Primary.TButton", background="#176c70", foreground="white", padding=(18, 10))
    style.map("Primary.TButton", background=[("active", "#11585c"), ("disabled", "#9aa8aa")])
    style.configure("TButton", padding=(12, 9))
    style.configure("Horizontal.TProgressbar", troughcolor="#e5eded", background="#176c70", bordercolor="#e5eded")
    style.configure("Treeview", rowheight=27, background="white", fieldbackground="white", foreground="#263941")
    style.configure("Treeview.Heading", font=("Helvetica", 11, "bold"), background="#e5eded")

    root.columnconfigure(0, weight=1)
    root.rowconfigure(0, weight=1)
    page = ttk.Frame(root, padding=24)
    page.grid(sticky="nsew")
    page.columnconfigure(0, weight=1)
    page.rowconfigure(5, weight=1)

    ttk.Label(page, text="Gesture recognition", style="Heading.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(page, text="ESP32 · 4 electrodes · 2-second recordings").grid(row=1, column=0, sticky="w", pady=(3, 20))

    controls = ttk.Frame(page)
    controls.grid(row=2, column=0, sticky="ew", pady=(0, 16))
    controls.columnconfigure(0, weight=1)
    port_value = tk.StringVar(value=port)
    ttk.Label(controls, text="Serial port").grid(row=0, column=0, sticky="w", pady=(0, 4))
    port_entry = ttk.Entry(controls, textvariable=port_value, font=("Helvetica", 12))
    port_entry.grid(row=1, column=0, sticky="ew", ipady=6, padx=(0, 10))
    capture_button = ttk.Button(controls, text="Capture gesture", style="Primary.TButton")
    capture_button.grid(row=1, column=1, padx=(0, 8))
    csv_button = ttk.Button(controls, text="Open CSV…")
    csv_button.grid(row=1, column=2)

    result_card = ttk.Frame(page, style="Card.TFrame", padding=20)
    result_card.grid(row=3, column=0, sticky="ew", pady=(0, 18))
    result_card.columnconfigure(0, weight=1)
    result_card.columnconfigure(1, weight=1)

    gesture_value = tk.StringVar(value="Ready")
    confidence_value = tk.StringVar(value="—")
    probability = tk.DoubleVar(value=0)
    status_value = tk.StringVar(value="Capture a gesture or open a recording CSV.")

    ttk.Label(result_card, text="Predicted gesture", style="Card.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(result_card, textvariable=gesture_value, style="Result.TLabel").grid(row=1, column=0, sticky="w", pady=(4, 3))
    ttk.Label(result_card, text="Estimated probability", style="Card.TLabel").grid(row=0, column=1, sticky="w")
    ttk.Label(result_card, textvariable=confidence_value, style="Result.TLabel").grid(row=1, column=1, sticky="w", pady=(4, 3))
    ttk.Progressbar(result_card, variable=probability, maximum=100).grid(row=2, column=1, sticky="ew", padx=(0, 4))
    ttk.Label(result_card, textvariable=status_value, style="Card.TLabel", wraplength=590).grid(row=3, column=0, columnspan=2, sticky="w", pady=(14, 0))

    ttk.Label(page, text="Recording history", font=("Helvetica", 14, "bold")).grid(row=4, column=0, sticky="w", pady=(0, 8))
    history = ttk.Frame(page)
    history.grid(row=5, column=0, sticky="nsew")
    history.columnconfigure(0, weight=1)
    history.rowconfigure(0, weight=1)

    columns = ("source", "actual", "prediction", "probability", "samples")
    table = ttk.Treeview(history, columns=columns, show="headings", selectmode="browse")
    for name, label, width in zip(columns, ("Recording", "Actual", "Predicted", "Probability", "Samples"), (210, 105, 120, 105, 70)):
        table.heading(name, text=label)
        table.column(name, width=width, minwidth=60, anchor="w")
    table.grid(row=0, column=0, sticky="nsew")
    scrollbar = ttk.Scrollbar(history, orient="vertical", command=table.yview)
    scrollbar.grid(row=0, column=1, sticky="ns")
    table.configure(yscrollcommand=scrollbar.set)

    events = Queue()
    busy = False
    live_count = 0

    def set_busy(value):
        nonlocal busy
        busy = value
        state = "disabled" if value else "normal"
        capture_button.configure(state=state)
        csv_button.configure(state=state)
        port_entry.configure(state=state)

    def run_job(job):
        if busy:
            return
        set_busy(True)

        def worker():
            try:
                job()
            except Exception as error:
                events.put(("error", str(error)))
            finally:
                events.put(("done", None))

        Thread(target=worker, daemon=True).start()

    def classify(recording, source):
        gesture, confidence = predict_gesture(model, recording)
        actual = recording["gesture"].iloc[0] if "gesture" in recording else "—"
        events.put(("result", (source, actual, gesture, confidence, len(recording))))

    def capture():
        nonlocal live_count
        selected_port = port_value.get().strip()
        if not selected_port:
            status_value.set("Enter the ESP32 serial port.")
            return
        live_count += 1
        source = f"Live #{live_count}"
        status_value.set("Connecting to ESP32…")

        def job():
            import serial

            with serial.Serial(selected_port, 115200, timeout=0.1) as ser:
                time.sleep(2)
                events.put(("status", "Perform the gesture now · recording for 2 seconds…"))
                recording = get_capacitance(ser, duration=2)
            events.put(("status", "Classifying recording…"))
            classify(recording, source)

        run_job(job)

    def open_csv(path=None):
        if path is None:
            path = filedialog.askopenfilename(filetypes=[("CSV recordings", "*.csv"), ("All files", "*")])
        if not path:
            return
        path = Path(path)
        status_value.set(f"Classifying {path.name}…")

        def job():
            for i, recording in enumerate(read_csv_trials(path), start=1):
                classify(recording, f"{path.name} #{i}")

        run_job(job)

    def show_result(gesture, confidence):
        gesture_value.set(gesture.title())
        confidence_value.set(f"{confidence:.1%}" if confidence is not None else "—")
        probability.set(float(confidence) * 100 if confidence is not None else 0)

    def select_recording(_event):
        selection = table.selection()
        if selection:
            _, _, gesture, confidence, _ = table.item(selection[0], "values")
            show_result(gesture, float(confidence.rstrip("%")) / 100 if confidence != "—" else None)

    def poll_events():
        try:
            while True:
                kind, value = events.get_nowait()
                if kind == "status":
                    status_value.set(value)
                elif kind == "result":
                    source, actual, gesture, confidence, samples = value
                    show_result(gesture, confidence)
                    item = table.insert("", "end", values=(source, actual, gesture, confidence_value.get(), samples))
                    table.see(item)
                    status_value.set(f"{source} · {samples} sensor samples classified.")
                elif kind == "error":
                    status_value.set(f"Error: {value}")
                elif kind == "done":
                    set_busy(False)
        except Empty:
            pass
        root.after(60, poll_events)

    def close():
        if busy:
            status_value.set("Wait for the active recording to finish before closing.")
        else:
            root.destroy()

    capture_button.configure(command=capture)
    csv_button.configure(command=open_csv)
    table.bind("<<TreeviewSelect>>", select_recording)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(60, poll_events)
    if initial_csv:
        root.after(100, lambda: open_csv(initial_csv))
    root.mainloop()
