"""Lightweight Windows Setup Installer GUI for ROVENTRA Control Centre."""

from __future__ import annotations

from pathlib import Path
import shutil
import subprocess
import sys
import tkinter as tk
from tkinter import messagebox, ttk

from roventra import __version__
from roventra.desktop.updater import create_desktop_shortcut


def _bundled_file(name: str) -> Path:
    if getattr(sys, "frozen", False):
        return Path(getattr(sys, "_MEIPASS", Path(sys.executable).parent)) / name
    return Path("dist") / name


def run_installer() -> None:
    install_dir = Path.home() / "AppData" / "Local" / "ROVENTRA"

    root = tk.Tk()
    root.title(f"ROVENTRA Control Centre Setup (v{__version__})")
    root.geometry("500x310")
    root.resizable(False, False)
    root.configure(bg="#0b1120")

    icon_src = _bundled_file("roventra_icon.ico")
    if icon_src.exists():
        try:
            root.iconbitmap(str(icon_src))
        except Exception:
            pass

    tk.Label(
        root,
        text="ROVENTRA Mission Control Centre",
        fg="#f8fafc",
        bg="#0b1120",
        font=("Segoe UI", 16, "bold"),
    ).pack(pady=(22, 4))

    tk.Label(
        root,
        text=f"Version {__version__}  |  Autonomous Robotics & Qraezev 3D DAG Brain",
        fg="#38bdf8",
        bg="#0b1120",
        font=("Segoe UI", 9, "bold"),
    ).pack(pady=(0, 16))

    tk.Label(
        root,
        text=f"Install location:\n{install_dir}",
        fg="#cbd5e1",
        bg="#0b1120",
        font=("Segoe UI", 9),
    ).pack(pady=(0, 12))

    var_desktop = tk.BooleanVar(value=True)
    var_launch = tk.BooleanVar(value=True)

    tk.Checkbutton(
        root,
        text="Create Desktop Icon & Start Menu Shortcut",
        variable=var_desktop,
        fg="#e2e8f0",
        bg="#0b1120",
        selectcolor="#1e293b",
        activebackground="#0b1120",
        activeforeground="#f8fafc",
        font=("Segoe UI", 10),
    ).pack(anchor="w", padx=64)

    tk.Checkbutton(
        root,
        text="Launch ROVENTRA Control Centre after install",
        variable=var_launch,
        fg="#e2e8f0",
        bg="#0b1120",
        selectcolor="#1e293b",
        activebackground="#0b1120",
        activeforeground="#f8fafc",
        font=("Segoe UI", 10),
    ).pack(anchor="w", padx=64, pady=(4, 14))

    status_var = tk.StringVar(value="Ready to install.")
    tk.Label(
        root, textvariable=status_var, fg="#94a3b8", bg="#0b1120", font=("Segoe UI", 9)
    ).pack()

    bar = ttk.Progressbar(root, length=370, mode="determinate")
    bar.pack(pady=(6, 16))

    def do_install() -> None:
        src_exe = _bundled_file("ROVENTRA_Control_Centre.exe")
        if not src_exe.exists():
            messagebox.showerror("Missing Payload", f"Could not find {src_exe}")
            return
        try:
            btn_install.config(state="disabled")
            status_var.set("Installing ROVENTRA Control Centre...")
            bar["value"] = 25
            root.update_idletasks()

            install_dir.mkdir(parents=True, exist_ok=True)
            dst_exe = install_dir / "ROVENTRA_Control_Centre.exe"
            dst_ico = install_dir / "roventra_icon.ico"
            shutil.copy2(src_exe, dst_exe)
            if icon_src.exists():
                shutil.copy2(icon_src, dst_ico)

            bar["value"] = 70
            root.update_idletasks()

            if var_desktop.get():
                status_var.set("Creating Desktop & Start Menu shortcuts...")
                create_desktop_shortcut(
                    target_exe=dst_exe,
                    icon_path=dst_ico if dst_ico.exists() else dst_exe,
                    shortcut_name="ROVENTRA Control Centre",
                    create_start_menu=True,
                )

            bar["value"] = 100
            status_var.set("Installation complete!")
            root.update_idletasks()

            if var_launch.get():
                subprocess.Popen([str(dst_exe)], cwd=str(install_dir), close_fds=True)
            else:
                messagebox.showinfo(
                    "ROVENTRA Installed",
                    f"Installed successfully to:\n{install_dir}\n\nYou can launch it from your Desktop icon.",
                )
            root.destroy()
        except Exception as exc:
            btn_install.config(state="normal")
            messagebox.showerror("Install Error", str(exc))

    btn_install = tk.Button(
        root,
        text="Install ROVENTRA",
        command=do_install,
        bg="#0284c7",
        fg="white",
        activebackground="#0369a1",
        activeforeground="white",
        font=("Segoe UI", 11, "bold"),
        relief="flat",
        padx=24,
        pady=8,
        cursor="hand2",
    )
    btn_install.pack()
    root.mainloop()


if __name__ == "__main__":
    run_installer()
