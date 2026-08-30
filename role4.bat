@echo off
setlocal EnableDelayedExpansion
chcp 65001 >nul 2>&1
title Role 4 - Local Visual Perception - one-click driver

REM ====================================================================
REM  role4.bat - one-click driver for Role 4 (packages\vision)
REM  SIH 2026 / PS 26171 - On-device Visual Perception for Browser Agents
REM
REM  Double-click for a menu, or pass a command for a non-interactive run:
REM
REM    role4.bat status     print the requirement matrix only (fast)
REM    role4.bat gate       full gate: typecheck, tests, build, docs, matrix
REM    role4.bat ui         build + serve + open the interactive demo in Chrome
REM    role4.bat demo       build + serve + open verification.html in Chrome
REM    role4.bat capture    demo + the R4 capture checklist + re-collect
REM    role4.bat collect    re-read saved browser cells, regenerate the docs
REM    role4.bat serve      start the local harness server only
REM    role4.bat stop       stop the harness server
REM    role4.bat install    npm install inside packages\vision
REM
REM  This file changes NO behaviour and produces NO numbers of its own. Every
REM  action is an existing npm script in packages\vision\package.json. All this
REM  adds is ordering plus an errorlevel check after each step, so a failure
REM  halts with a readable message instead of scrolling past.
REM ====================================================================

set "REPO=%~dp0"
if "%REPO:~-1%"=="\" set "REPO=%REPO:~0,-1%"
REM NOT named VISION: the Node demo reads an env var called VISION, and shadowing
REM it here would silently switch the demo into real-detector mode.
set "VDIR=%REPO%\packages\vision"
set "PORT=5599"
REM 127.0.0.1 and not localhost: serve.mjs binds IPv4 only, and Windows resolves
REM "localhost" to ::1 first - which looks exactly like the server never started.
set "URL=http://127.0.0.1:%PORT%/benchmarks/verification.html"
REM The interactive demo. Same server, same bundle - a different page, so the
REM readiness probe below still uses %URL% and this only decides what opens.
set "UIURL=http://127.0.0.1:%PORT%/benchmarks/vision-demo.html"
set "INTERACTIVE=1"
set "EXITCODE=0"

if not exist "%VDIR%\package.json" (
  echo [role4] ERROR: cannot find "%VDIR%\package.json"
  echo [role4] Keep role4.bat in the repository root, next to the packages\ folder.
  goto :end
)
where node >nul 2>&1
if errorlevel 1 (
  echo [role4] ERROR: node is not on PATH. Install Node 20 or newer, then reopen this window.
  goto :end
)

set "CMD=%~1"
if not "%CMD%"=="" set "INTERACTIVE=0"
if "%CMD%"=="" goto :menu
goto :dispatch
REM ---- chunk marker: MENU ----

:menu
cls
echo ==================================================================
echo    ROLE 4 - Local Visual Perception   (packages\vision)
echo    SIH 2026 / PS 26171 - on-device, in-browser, no server calls
echo ==================================================================
echo.
echo    [1]  Quick status         requirement matrix only (a few seconds)
echo    [2]  Verify EVERYTHING    typecheck + unit tests + build + docs + matrix
echo.
echo    [D]  INTERACTIVE demo     paste any screenshot, see what the pipeline sees
echo    [3]  DEMO for judges      serve + open verification.html in Chrome
echo    [4]  CAPTURE browser cell the manual step that closes R4
echo    [5]  Re-collect evidence  run after you saved browser cells
echo.
echo    [6]  Node CLI demo        perceive^(^) on a synthetic page, in the terminal
echo    [7]  Open the report docs status + provenance + model selection
echo.
echo    [8]  Stop the harness server
echo    [9]  npm install          first-time setup / after a git pull
echo    [0]  Exit
echo.
set "CMD="
set "PICK="
set /p "PICK=Choose [0-9] or [D]: "
if /i "%PICK%"=="D" set "CMD=ui"
if "%PICK%"=="1" set "CMD=status"
if "%PICK%"=="2" set "CMD=gate"
if "%PICK%"=="3" set "CMD=demo"
if "%PICK%"=="4" set "CMD=capture"
if "%PICK%"=="5" set "CMD=collect"
if "%PICK%"=="6" set "CMD=nodedemo"
if "%PICK%"=="7" set "CMD=docs"
if "%PICK%"=="8" set "CMD=stop"
if "%PICK%"=="9" set "CMD=install"
if "%PICK%"=="0" goto :end
if "%CMD%"=="" goto :menu
REM ---- chunk marker: DISPATCH ----

:dispatch
if /i "%CMD%"=="status"   goto :do_status
if /i "%CMD%"=="gate"     goto :do_gate
if /i "%CMD%"=="ui"       goto :do_ui
if /i "%CMD%"=="demo"     goto :do_demo
if /i "%CMD%"=="capture"  goto :do_capture
if /i "%CMD%"=="collect"  goto :do_collect
if /i "%CMD%"=="nodedemo" goto :do_nodedemo
if /i "%CMD%"=="docs"     goto :do_docs
if /i "%CMD%"=="serve"    goto :do_serve
if /i "%CMD%"=="stop"     goto :do_stop
if /i "%CMD%"=="install"  goto :do_install
echo [role4] unknown command "%CMD%". Run role4.bat with no arguments for the menu.
set "EXITCODE=2"
goto :end

REM --------------------------------------------------------------- status
:do_status
call :guard_modules || goto :failed
call :run "requirement matrix (derived from artifacts on disk, never stored)" "verify:matrix" || goto :failed
goto :done

REM ----------------------------------------------------------------- gate
:do_gate
call :guard_modules || goto :failed
echo.
echo [role4] Full gate. Anything that fails stops the run - that is the point.
call :run "1/7  strict typecheck (src + tests + scripts + benchmarks)" "typecheck"          || goto :failed
call :run "2/7  unit tests (deterministic, injected fakes, no downloads)" "test"            || goto :failed
call :run "3/7  browser bundle for verification.html" "verify:build"                        || goto :failed
call :run "4/7  collect evidence into verification-manifest.json" "evidence:collect"        || goto :failed
call :run "5/7  regenerate the generated docs" "status:doc"                                 || goto :failed
call :run "6/7  doc staleness gate (fails if any number drifted)" "status:doc -- --check"   || goto :failed
call :run "7/7  requirement matrix" "verify:matrix"                                         || goto :failed
echo.
echo [role4] GATE PASSED. Every number in the docs matches the artifacts on disk.
goto :done

REM -------------------------------------------------------------- collect
:do_collect
call :guard_modules || goto :failed
echo.
echo [role4] Re-reading benchmarks\results\ and regenerating everything derived from it.
call :run "collect evidence" "evidence:collect"        || goto :failed
call :run "regenerate docs" "status:doc"               || goto :failed
call :run "requirement matrix" "verify:matrix"         || goto :failed
goto :done
REM ---- chunk marker: DEMO ----

REM ------------------------------------------------------------------- ui
:do_ui
call :guard_modules || goto :failed
call :run "build the browser bundle" "verify:build" || goto :failed
call :startserver || goto :failed
call :openui
echo.
echo ==================================================================
echo   INTERACTIVE DEMO - vision-demo.html
echo ==================================================================
echo.
echo   %UIURL%
echo.
echo   Paste a screenshot with Ctrl+V, drag one onto the page, or click
echo   "Choose image". Then "Analyze locally". It runs the SAME pipeline
echo   the benchmarks run - createDefaultPipeline, perceive,
echo   summarizeScreen, toVisualContext - and nothing else.
echo.
echo   What to point at, in order:
echo     1. ORIGINAL SCREEN - the real width x height and format, read from
echo        the file. Nothing is resized, cropped or re-encoded.
echo     2. VISION DETECTIONS - hover a box or a row and the two link.
echo        Click to lock it and read every field of that one detection.
echo     3. SCREEN STATE - page type, WHO decided it (heuristic, vit or
echo        fused), and the state facts. That is metric 1.
echo     4. VISUAL CONTEXT - the v_N ids the agent acts by, never a CSS
echo        selector.
echo     5. WHERE THIS GOES - VisionDetection[] to Role 5 (privacy),
echo        ScreenState + VisualContext to the agent. Role 4 is the eye.
echo.
echo   SAY BOTH OF THESE OUT LOUD - the page says them too:
echo     - the image never leaves the tab, but the FIRST run downloads
echo       model weights from a CDN. After that, inference is on-device.
echo     - "Current run" is wall-clock on this machine. It is exploratory,
echo       NOT a benchmark. The scored numbers live in benchmarks\results\
echo       and this page cannot touch them - it writes nothing at all.
echo.
echo   Safe with any screenshot: the page has no save, export or upload
echo   path. Prefer a synthetic one anyway - a real face is PII.
echo.
echo   Server window is titled "role4 verify:serve" - Ctrl+C there, or
echo   menu option [8], stops it.
echo.
goto :done

REM ----------------------------------------------------------------- demo
:do_demo
call :guard_modules || goto :failed
call :run "build the browser bundle" "verify:build" || goto :failed
call :startserver || goto :failed
call :openbrowsers
echo.
echo ==================================================================
echo   DEMO SCRIPT - what to click, and what it proves
echo ==================================================================
echo.
echo   The page is served from 127.0.0.1 only. Everything below runs
echo   IN THE BROWSER. No screen pixels and no recognised text ever
echo   leave the machine - that is the whole point of the role.
echo.
echo   1. Top of the page: runtime + WebGPU probe. Say the browser name
echo      and the execution provider out loud - every latency number in
echo      this project is labelled with both, because a number without
echo      its backend is meaningless.
echo.
echo   2. "Run all applicable live checks". In one pass it runs the DETR
echo      detector, the MobileCLIP ViT page-type classifier, tesseract
echo      OCR, screen-state summarisation, MediaPipe BlazeFace and the
echo      ROI planner.
echo.
echo   3. Scroll to the requirement matrix at the bottom. It is COMPUTED
echo      from evidence every time the page renders - never stored. Point
echo      at a PARTIAL row and read its evidence string: it says exactly
echo      what is missing. That is the pitch.
echo.
echo   4. To show the fallback story, set backend to "wasm" and re-run.
echo      Same graph, several times slower. Then back to "auto".
echo.
echo   Server window is titled "role4 verify:serve" - Ctrl+C there, or
echo   menu option [8], stops it.
echo.
goto :done

REM -------------------------------------------------------------- capture
:do_capture
call :guard_modules || goto :failed
call :run "build the browser bundle" "verify:build" || goto :failed
call :startserver || goto :failed
call :openbrowsers
call :capture_checklist
echo.
echo [role4] When the JSON files are in packages\vision\benchmarks\results\,
set "GO="
set /p "GO=press ENTER to re-collect and re-derive the matrix (or Ctrl+C to skip): "
call :run "collect evidence" "evidence:collect"  || goto :failed
call :run "regenerate docs" "status:doc"         || goto :failed
call :run "requirement matrix" "verify:matrix"   || goto :failed
goto :done
REM ---- chunk marker: CHECKLIST ----

:capture_checklist
echo.
echo ==================================================================
echo   CAPTURE CHECKLIST - this is the one step no script can do
echo ==================================================================
echo.
echo   R4 needs MediaPipe BlazeFace to LOAD AND EXECUTE inside a real
echo   browser page. The Node reference detector is a person-proxy, not
echo   BlazeFace, and is never reported as such - so no Node run can
echo   ever close that row. A human at a real browser has to.
echo.
echo   In the browser window that just opened:
echo.
echo     1. Leave the "local image" picker EMPTY. The default synthetic
echo        dashboard (packages\vision\tests\test-image.png, 1920x1080) is
echo        the workload the generated tables quote. Every cell has to
echo        measure the SAME input or no WebGPU-vs-WASM ratio can be stated,
echo        and a cell measured on an image that is not in the repo is not
echo        reproducible by anyone else.
echo     2. Set  backend = webgpu  and  warm iters = 5
echo     3. Click  "Run all applicable live checks"  and let it finish
echo        (first run downloads model weights - be patient)
echo     4. Set  backend = wasm  and click "Run all applicable live checks"
echo        a second time. Do NOT reload the page: the accumulator keeps
echo        both, so this one tab now holds the webgpu AND the wasm cell.
echo     5. Click  "Save browser cells (JSON)"  - two files drop out
echo     6. Move the downloaded browser-*.json into:
echo          %VDIR%\benchmarks\results\
echo        overwriting the old file of the same name
echo     7. Repeat 1-6 in the OTHER browser. Chrome AND Firefox are both
echo        named in the problem statement, so both rows must be real runs.
echo.
echo   THE ONE RULE THAT MATTERS: whatever cell you re-save, the DETECTOR
echo   must have run in that same session. Saving overwrites by filename,
echo   so a ViT-only session would replace the cell and take the DETR
echo   latency figure with it - and the generated tables quote it.
echo   "Run all applicable live checks" always includes the detector.
echo.
echo   The default dashboard contains SYNTHETIC portraits, so BlazeFace
echo   should report a non-zero count. A 0 still closes R4 - the run proves
echo   BlazeFace executed client-side, which is the part no unit test can -
echo   but on this fixture treat 0 as a miss worth re-running rather than
echo   as "no face was present". Never commit a real photo: a real face is
echo   PII and the artifacts deliberately store the count, never the boxes.
echo.
echo   MUST be real Chrome or real Firefox. An Electron/WebView shell
echo   reports as chromium-embedded and is capped at PARTIAL on purpose:
echo   the measurement is ours to report, the label "Chrome" is not ours
echo   to hand out.
echo.
echo   WHY ALL FOUR, NOW: the fixture was replaced. Any cell still on disk
echo   from the old one names it and its size, so the tables label it a
echo   superseded default fixture and ask for a re-capture. Re-saving all
echo   four on test-image.png is what clears that and restores the ratios.
echo.
exit /b 0
REM ---- chunk marker: TAIL ----

REM ------------------------------------------------------------ nodedemo
:do_nodedemo
call :guard_modules || goto :failed
echo.
echo   [a] fast    heuristic + OCR only, no model downloads
echo   [b] full    real DETR detector + MobileCLIP ViT (downloads weights once)
echo.
set "MODE="
set /p "MODE=Choose [a/b] (default a): "
pushd "%VDIR%" || goto :failed
if /i "%MODE%"=="b" (
  echo [role4] VISION=1 PAGETYPE=1 npm run demo
  set "VISION=1"
  set "PAGETYPE=1"
)
call npm run demo
set "RC=%ERRORLEVEL%"
set "VISION="
set "PAGETYPE="
popd
if not "%RC%"=="0" goto :failed
goto :done

REM ----------------------------------------------------------------- docs
:do_docs
start "" "%REPO%\docs\vision\role4-status.md"
start "" "%REPO%\docs\vision\eval-provenance.md"
start "" "%REPO%\docs\vision\model-selection.md"
start "" "%REPO%\docs\vision\browser-verification.md"
echo [role4] opened the four report docs in your default markdown viewer.
echo [role4] role4-status.md is GENERATED - never hand-edit it; run option [2] instead.
goto :done

REM ---------------------------------------------------------------- serve
:do_serve
call :guard_modules || goto :failed
call :run "build the browser bundle" "verify:build" || goto :failed
call :startserver || goto :failed
echo [role4] %URL%
goto :done

REM ----------------------------------------------------------------- stop
:do_stop
call :stopserver
goto :done

REM -------------------------------------------------------------- install
:do_install
echo.
echo ---- npm install (packages\vision)
pushd "%VDIR%" || goto :failed
call npm install
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" goto :failed
echo [role4] dependencies installed.
goto :done
REM ---- chunk marker: HELPERS ----

REM ============================ helpers ==============================

REM :run "<human label>" "<npm script, args included>"
:run
echo.
echo ---- %~1
echo      npm run %~2
pushd "%VDIR%" || exit /b 1
call npm run %~2
set "RC=%ERRORLEVEL%"
popd
if not "%RC%"=="0" (
  echo.
  echo [role4] FAILED: npm run %~2   ^(exit code %RC%^)
  exit /b %RC%
)
exit /b 0

:guard_modules
if exist "%VDIR%\node_modules\.package-lock.json" exit /b 0
if exist "%VDIR%\node_modules" exit /b 0
echo [role4] node_modules is missing - installing dependencies first.
pushd "%VDIR%" || exit /b 1
call npm install
set "RC=%ERRORLEVEL%"
popd
exit /b %RC%

:isup
curl -s -o NUL --max-time 3 "%URL%" >nul 2>&1
exit /b %ERRORLEVEL%

:waitport
set /a WP=0
:waitport_loop
call :isup
if not errorlevel 1 exit /b 0
set /a WP+=1
if %WP% GEQ 45 exit /b 1
ping -n 2 127.0.0.1 >nul 2>&1
goto :waitport_loop

:startserver
call :isup
if not errorlevel 1 (
  echo [role4] harness server already listening on 127.0.0.1:%PORT%
  exit /b 0
)
echo [role4] starting the harness server in its own window...
start "role4 verify:serve  (Ctrl+C to stop)" /D "%VDIR%" cmd /k npm run verify:serve
call :waitport
if errorlevel 1 (
  echo [role4] the server never answered %URL%
  echo [role4] look at the "role4 verify:serve" window for the reason
  echo [role4] ^(most common: port %PORT% already taken by an older run^)
  exit /b 1
)
echo [role4] server up: %URL%
exit /b 0
REM ---- chunk marker: HELPERS2 ----

:stopserver
set "KILLED=0"
for /f "tokens=5" %%p in ('netstat -ano ^| findstr /i "LISTENING" ^| findstr ":%PORT% "') do (
  taskkill /f /pid %%p >nul 2>&1
  if not errorlevel 1 set "KILLED=1"
)
if "%KILLED%"=="1" (
  echo [role4] stopped the harness server on port %PORT%.
) else (
  echo [role4] nothing was listening on port %PORT%.
)
exit /b 0

REM Chrome and Firefox are not on PATH on a normal Windows install, so look in
REM the three real install locations, then fall back to the App Paths registry
REM key that the shell itself uses.
:findchrome
set "CHROME="
if exist "%ProgramFiles%\Google\Chrome\Application\chrome.exe"      set "CHROME=%ProgramFiles%\Google\Chrome\Application\chrome.exe"
if exist "%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe" set "CHROME=%ProgramFiles(x86)%\Google\Chrome\Application\chrome.exe"
if exist "%LocalAppData%\Google\Chrome\Application\chrome.exe"      set "CHROME=%LocalAppData%\Google\Chrome\Application\chrome.exe"
if not defined CHROME (
  for /f "tokens=2,*" %%a in ('reg query "HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\chrome.exe" /ve 2^>nul ^| findstr /i "REG_SZ"') do set "CHROME=%%~b"
)
exit /b 0

:findfirefox
set "FIREFOX="
if exist "%ProgramFiles%\Mozilla Firefox\firefox.exe"      set "FIREFOX=%ProgramFiles%\Mozilla Firefox\firefox.exe"
if exist "%ProgramFiles(x86)%\Mozilla Firefox\firefox.exe" set "FIREFOX=%ProgramFiles(x86)%\Mozilla Firefox\firefox.exe"
if not defined FIREFOX (
  for /f "tokens=2,*" %%a in ('reg query "HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\firefox.exe" /ve 2^>nul ^| findstr /i "REG_SZ"') do set "FIREFOX=%%~b"
)
exit /b 0

:openbrowsers
call :findchrome
call :findfirefox
if defined CHROME (
  echo [role4] opening real Chrome: %CHROME%
  start "" "%CHROME%" "%URL%"
) else (
  echo [role4] Chrome not found in the usual locations - using your default browser.
  echo [role4] WARNING: R4 needs a REAL Chrome or Firefox. An Electron/WebView
  echo [role4] shell reports as chromium-embedded and is capped at PARTIAL.
  start "" "%URL%"
)
if defined FIREFOX (
  echo.
  set "FF="
  set /p "FF=Open Firefox as well, for the second browser cell? [y/N]: "
  if /i "!FF!"=="y" start "" "%FIREFOX%" "%URL%"
)
exit /b 0

REM Same executable lookup as :openbrowsers, but for the interactive demo page.
REM Deliberately a separate label: :openbrowsers opens the verification harness
REM and prompts for the second browser, which is what the R4 capture flow needs.
REM One browser is enough here - this page produces no evidence cell.
:openui
call :findchrome
if defined CHROME (
  echo [role4] opening real Chrome: %CHROME%
  start "" "%CHROME%" "%UIURL%"
) else (
  echo [role4] Chrome not found in the usual locations - using your default browser.
  start "" "%UIURL%"
)
exit /b 0

:failed
echo.
echo ==================================================================
echo   [role4] STOPPED on a failure. Nothing after the failing step ran.
echo   Scroll up for the first error - that is the real one.
echo ==================================================================
if "%INTERACTIVE%"=="1" goto :done
set "EXITCODE=1"
goto :end

:done
if "%INTERACTIVE%"=="1" (
  echo.
  echo Press any key to return to the menu...
  pause >nul
  goto :menu
)
goto :end

:end
if "%INTERACTIVE%"=="1" (
  echo.
  echo Bye.
  ping -n 2 127.0.0.1 >nul 2>&1
)
REM One line on purpose: %EXITCODE% is expanded before endlocal discards it.
endlocal & exit /b %EXITCODE%
