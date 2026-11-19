#Requires AutoHotkey v2.0
#SingleInstance Force
; Ctrl+Win+G toggles the Granite live-caption overlay, the same way
; Ctrl+Win+L toggles Windows Live Captions.
;
; The overlay's own hotkeys (Ctrl+Alt+C hide/show, Ctrl+Alt+Up/Down move,
; Ctrl+Alt+Q quit) only exist while it is running -- this script is what
; starts it in the first place, so it lives in the Startup folder.

APPDIR := A_ScriptDir
PYW    := APPDIR "\.venv\Scripts\pythonw.exe"

; The model takes a few seconds to load, during which the new process is not
; yet visible to CaptionsPids(). Without this guard a second press in that
; window starts a duplicate, which then dies on the busy audio device.
global Starting := false

^#g:: {
    global Starting
    pids := CaptionsPids()
    if (pids.Length) {
        for pid in pids
            ProcessClose(pid)
        Starting := false
        Notify("Captions off")
        return
    }
    if (Starting) {
        Notify("Captions still starting...")
        return
    }
    if !FileExist(PYW) {
        MsgBox "Not found:`n" PYW, "Granite Captions", 48
        return
    }
    Starting := true
    SetTimer () => (Starting := false), -12000
    Run '"' PYW '" captions.py', APPDIR, "Hide"
    Notify("Captions starting...")
}

; Every running captions.py, as an array of pids.
CaptionsPids() {
    pids := []
    query := "SELECT ProcessId,CommandLine FROM Win32_Process WHERE Name='pythonw.exe'"
    for proc in ComObjGet("winmgmts:").ExecQuery(query)
        if InStr(proc.CommandLine, "captions.py")
            pids.Push(proc.ProcessId)
    return pids
}

Notify(text) {
    ToolTip text
    SetTimer () => ToolTip(), -1500
}
