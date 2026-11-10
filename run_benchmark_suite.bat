@echo off
setlocal enabledelayedexpansion

rem ============================================================
rem  run_benchmark_suite.bat
rem
rem  Esegue i 9 test (3 filtri x 3 risoluzioni) sull'immagine indicata,
rem  ripetendo OGNUNO 10 volte, e salva tutto l'output in un unico file
rem  di log (benchmark_log_<nomeimmagine>.txt)
rem  I 9 test:
rem    1) gaussian  - risoluzione originale dell'immagine data in input (nessun resize)
rem    2) laplacian - risoluzione originale
rem    3) sobel     - risoluzione originale
rem    4) gaussian  - 1024x1024 (ridimensionata)
rem    5) sobel     - 1024x1024
rem    6) laplacian - 1024x1024
rem    7) gaussian  - 2048x2048 (ridimensionata)
rem    8) laplacian - 2048x2048
rem    9) sobel     - 2048x2048
rem  (i primi tre test usano la risoluzione nativa dell'immagine, qualunque
rem  essa sia -- il log dell'exe stampa comunque le dimensioni esatte usate,
rem  quindi non serve che il batch le conosca in anticipo)
rem
rem  Usa lo stesso png_pgm_convert.exe (conversione PNG<->PGM con resize)
rem  e lo stesso eseguibile CUDA gia' usato da run_filter.bat / run_filter_v2.bat.
rem
rem  Funziona con QUALSIASI immagine PNG: i file
rem  intermedi (PGM di lavoro) e il file di log vengono nominati in base
rem  al nome dell'immagine data in input, cosi' è possibile lanciare la suite
rem  su piu' immagini diverse, nella stessa cartella, senza che i
rem  risultati di una si sovrascrivano con quelli di un'altra.
rem
rem  Uso, da dentro la cartella della soluzione (quella con x64\Release\):
rem      run_benchmark_suite.bat immagine.png
rem  L'immagine e' obbligatoria, va indicata ogni volta.
rem
rem  Esempi:
rem      run_benchmark_suite.bat lady.png       -> genera benchmark_log_lady.txt
rem      run_benchmark_suite.bat sitting_man.png -> genera benchmark_log_sitting_man.txt
rem
rem ============================================================

rem --- percorsi: ---
set EXE=x64\Release\CudaRuntime2.exe
set CONVERTER=x64\Release\png_pgm_convert.exe
set REPEATS=10

set INPUT_PNG=%~1
if "%INPUT_PNG%"=="" (
    echo Uso: run_benchmark_suite.bat immagine.png
    echo Esempio: run_benchmark_suite.bat lady.png
    exit /b 1
)

rem --- nome base dell'immagine (senza percorso ne' estensione), usato per
rem     dare un nome univoco ai file di lavoro e al log di questa run ---
set BASENAME=%~n1
set BENCH_NATIVE=bench_%BASENAME%_native.pgm
set BENCH_1024=bench_%BASENAME%_1024.pgm
set BENCH_2048=bench_%BASENAME%_2048.pgm
set LOG=benchmark_log_%BASENAME%.txt

if not exist "%INPUT_PNG%" (
    echo ERRORE: non trovo "%INPUT_PNG%" in questa cartella.
    exit /b 1
)
if not exist "%EXE%" (
    echo ERRORE: non trovo "%EXE%".
    echo Correggi la variabile EXE con il percorso reale dell'eseguibile CUDA.
    exit /b 1
)
if not exist "%CONVERTER%" (
    echo ERRORE: non trovo "%CONVERTER%".
    exit /b 1
)

echo ============================================================ > "%LOG%"
echo  Benchmark suite - immagine: %INPUT_PNG% - %REPEATS% run per test >> "%LOG%"
echo  Data/ora: %DATE% %TIME% >> "%LOG%"
echo ============================================================ >> "%LOG%"

echo.
echo === preparazione immagini (risoluzione originale, 1024, 2048) ===
"%CONVERTER%" to_pgm "%INPUT_PNG%" "%BENCH_NATIVE%"
if errorlevel 1 ( echo ERRORE nella conversione a risoluzione originale. & exit /b 1 )
"%CONVERTER%" to_pgm "%INPUT_PNG%" "%BENCH_1024%" 1024 1024
if errorlevel 1 ( echo ERRORE nella conversione a 1024x1024. & exit /b 1 )
"%CONVERTER%" to_pgm "%INPUT_PNG%" "%BENCH_2048%" 2048 2048
if errorlevel 1 ( echo ERRORE nella conversione a 2048x2048. & exit /b 1 )

set /a TOTAL=9*%REPEATS%
set /a DONE=0

call :run_test "%BENCH_NATIVE%" gaussian  "1 gaussian native-res"
call :run_test "%BENCH_NATIVE%" laplacian "2 laplacian native-res"
call :run_test "%BENCH_NATIVE%" sobel     "3 sobel native-res"
call :run_test "%BENCH_1024%"   gaussian  "4 gaussian 1024x1024"
call :run_test "%BENCH_1024%"   sobel     "5 sobel 1024x1024"
call :run_test "%BENCH_1024%"   laplacian "6 laplacian 1024x1024"
call :run_test "%BENCH_2048%"   gaussian  "7 gaussian 2048x2048"
call :run_test "%BENCH_2048%"   laplacian "8 laplacian 2048x2048"
call :run_test "%BENCH_2048%"   sobel     "9 sobel 2048x2048"

echo.
echo Fatto. !TOTAL! run completate. Risultati completi in "%LOG%".
endlocal
exit /b 0

rem ---- subroutine: esegue un test REPEATS volte, loggando ogni run ----
:run_test
set PGM=%~1
set FILTER=%~2
set LABEL=%~3
for /L %%r in (1,1,%REPEATS%) do (
    set /a DONE+=1
    echo ------------------------------------------------------------ >> "%LOG%"
    echo TEST !LABEL! - run %%r/%REPEATS% >> "%LOG%"
    echo ------------------------------------------------------------ >> "%LOG%"
    echo [!DONE!/%TOTAL%] test !LABEL!, run %%r/%REPEATS% ...
    "%EXE%" "%PGM%" %FILTER% "bench_%BASENAME%_out_cpu.pgm" "bench_%BASENAME%_out_naive.pgm" "bench_%BASENAME%_out_shared.pgm" "bench_%BASENAME%_out_seg.pgm" >> "%LOG%" 2>&1
    if errorlevel 1 echo *** RUN FALLITA - errorlevel !errorlevel! *** >> "%LOG%"
)
exit /b 0