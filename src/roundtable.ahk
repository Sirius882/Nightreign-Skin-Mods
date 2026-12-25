#Requires AutoHotkey v2.0
#SingleInstance Ignore
#NoTrayIcon
; Run only after checking the character is alone at Roundtable Hold.
; Supplying the running game PID is mandatory. No focus switching.
SetKeyDelay(-1, -1)
if A_Args.Length != 2 || !RegExMatch(A_Args[1], "^\d+$")
    ExitApp(2)
mode := A_Args[2]
target := "ahk_exe nightreign.exe ahk_pid " A_Args[1]
game := WinExist(target)
if !game || WinGetTitle(game) != "ELDEN RING NIGHTREIGN"
    ExitApp(3)
if mode = "probe" {
    FileAppend(WinGetTitle(game) ":" WinGetClass(game) ":nightreign.exe", "*", "UTF-8-RAW")
    ExitApp()
}
if !(mode = "walk" || mode = "turn" || mode = "menu" || mode = "wardrobe"
    || mode = "front" || mode = "back" || mode = "across" || mode = "confirm" || mode = "idle" || mode = "ready" || mode = "portrait"
    || mode = "jump" || mode = "compare" || mode = "returnpath" || mode = "approach" || mode = "east" || mode = "sprint" || mode = "leap" || mode = "dash" || mode = "runjump" || mode = "shuttle" || mode = "stride" || mode = "bounce"
    || mode = "acceptF" || mode = "previous" || mode = "next" || mode = "right" || mode = "left" || mode = "down" || mode = "up" || mode = "cancel")
    ExitApp(4)
held := ""
extraHeld := []
OnExit(ReleaseKeys)
start := A_TickCount
logFile := A_ScriptDir "\..\temp\roundtable-" A_Args[1] "-" mode "-" start ".tsv"
FileAppend("millis" Chr(9) "action" Chr(10),logFile,"UTF-8-RAW")
Record(action) {
    global logFile, start
    FileAppend((A_TickCount - start) Chr(9) action Chr(10),logFile,"UTF-8-RAW")
}
ReleaseKeys(*) {
    global held, extraHeld
    while extraHeld.Length
        SendEvent("{Blind}{" extraHeld.Pop() " up}")
    if held != "" {
        SendEvent("{" held " up}")
        held := ""
    }
}
Guard() {
    global game, target, start
    if !WinActive(target) || WinActive(target) != game || GetKeyState("Pause","P") || A_TickCount-start > 21000 {
        ReleaseKeys()
        Record("aborted")
        ExitApp(5)
    }
}
WaitHere(ms) {
    endAt := A_TickCount + ms
    loop {
        Guard()
        left := endAt - A_TickCount
        if left <= 0
            return
        Sleep(Min(10,left))
    }
}
Step(key, duration, rest) {
    global held
    codes := Map("W","sc011","A","sc01E","S","sc01F","D","sc020","Esc","sc001","F5","sc03F","E","sc012","V","sc02F","F","sc021","Space","sc039","F1","sc03B","F2","sc03C","Right","sc14D","Left","sc14B","Down","sc150","Up","sc148","Q","sc010")
    Guard()
    held := codes[key]
    SendEvent("{" held " down}")
    Record(key " down")
    WaitHere(duration)
    ReleaseKeys()
    Record(key " up")
    WaitHere(rest)
}
RunAcross(direction, jump) {
    global held, extraHeld
    Guard()
    held := direction = "A" ? "sc01E" : "sc020"
    SendEvent("{Blind}{" held " down}")
    Record(direction " down")
    WaitHere(185)
    extraHeld.Push("sc02A")
    SendEvent("{Blind}{sc02A down}")
    Record("Shift down")
    WaitHere(475)
    if jump {
        extraHeld.Push("sc039")
        SendEvent("{Blind}{sc039 down}")
        Record("Space down")
        WaitHere(125)
        SendEvent("{Blind}{sc039 up}")
        extraHeld.Pop()
        Record("Space up")
        WaitHere(190)
    } else {
        WaitHere(510)
    }
    ReleaseKeys()
    Record(direction " and Shift up")
}
Guard()
if mode = "ready" {
    Record("foreground")
} else if mode = "wardrobe" {
    Step("F5",120,150)
} else if mode = "portrait" {
    Step("V",100,550)
} else if mode = "acceptF" {
    Step("F",105,220)
} else if mode = "confirm" {
    Step("E",105,220)
} else if mode = "previous" || mode = "next" || mode = "right" || mode = "left" || mode = "down" || mode = "up" || mode = "cancel" {
    keys := Map("previous","F1","next","F2","right","Right","left","Left","down","Down","up","Up","cancel","Q")
    Step(keys[mode],105,195)
} else if mode = "jump" {
    Step("Space",135,1790)
} else if mode = "bounce" {
    WaitHere(440)
    Step("Space",150,1980)
    Step("S",410,930)
    Step("Space",140,2130)
    Step("W",410,1520)
} else if mode = "sprint" || mode = "leap" || mode = "dash" || mode = "runjump" {
    firstRight := mode = "dash" || mode = "runjump"
    jumping := mode = "leap" || mode = "runjump"
    WaitHere(520)
    RunAcross(firstRight ? "D" : "A",jumping)
    WaitHere(jumping ? 1560 : 110)
    RunAcross(firstRight ? "A" : "D",jumping)
    WaitHere(1760)
} else if mode = "compare" {
    WaitHere(620)
    Step("Space",135,1690)
    Step("D",565,75)
    Step("A",1045,65)
    Step("D",475,1510)
    Step("S",320,1080)
    Step("Space",135,1850)
    Step("W",325,1000)
    Step("A",575,75)
    Step("D",1010,75)
    Step("A",470,1850)
} else if mode = "returnpath" || mode = "approach" {
    Step(mode = "returnpath" ? "S" : "W",985,995)
} else if mode = "shuttle" {
    WaitHere(480)
    Step("D",490,65)
    Step("A",945,65)
    Step("D",485,1550)
    Step("A",470,80)
    Step("D",930,80)
    Step("A",480,1650)
} else if mode = "stride" {
    WaitHere(480)
    Step("S",1140,85)
    Step("W",1110,1550)
} else if mode = "idle" {
    WaitHere(3200)
} else if mode = "across" || mode = "east" {
    Step(mode = "across" ? "A" : "D",520,1320)
} else if mode = "front" || mode = "back" {
    Step(mode = "front" ? "S" : "W",280,1450)
} else if mode = "menu" {
    Step("Esc",120,100)
} else {
    WaitHere(1050)
    if mode = "walk" {
        Step("A",390,850)
        Step("D",700,950)
        Step("A",370,1200)
        Step("S",600,1250)
        Step("W",600,1250)
        Step("D",430,85)
        Step("A",510,1200)
        Step("S",375,1050)
        Step("W",425,1850)
    } else {
        Step("D",550,75)
        Step("A",850,75)
        Step("D",450,1400)
        Step("S",660,110)
        Step("W",650,1200)
        Step("A",330,60)
        Step("D",340,1400)
        Step("S",345,1800)
    }
}
Record("complete")

