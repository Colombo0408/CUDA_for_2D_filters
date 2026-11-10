@echo off
setlocal

rem ============================================================
rem  run_filter.bat
rem
rem
rem
rem  Metti questo file .bat in:
rem    C:\Users\Fabio Colombo\Desktop\ACA\CudaRuntime2\
rem  (la cartella della soluzione, quella che contiene anche x64\Release\)
rem
rem  Uso, da dentro quella cartella:
rem      run_filter.bat immagine.png [gaussian|laplacian|sobel] [larghezza altezza]
rem
rem  Il filtro e' facoltativo (default: gaussian). Il resize e' facoltativo
rem  e va sempre DOPO il filtro, se lo specifichi.
rem
rem  Esempi:
rem      run_filter.bat foto.png                       (gaussian, risoluzione originale)
rem      run_filter.bat foto.png laplacian              (laplaciano, risoluzione originale)
rem      run_filter.bat foto.png sobel 1024 1024        (sobel, ridimensionata a 1024x1024)
rem      run_filter.bat foto.png 1024 1024              (gaussian, ridimensionata: compatibile
rem                                                          con la vecchia sintassi senza filtro)
rem ============================================================

rem --- percorsi ---
set EXE=x64\Release\CudaRuntime2.exe
set CONVERTER=x64\Release\png_pgm_convert.exe

if "%~1"=="" (
    echo Uso: run_filter.bat immagine.png [gaussian^|laplacian^|sobel] [larghezza altezza]
    echo Esempio: run_filter.bat foto.png
    echo Esempio con filtro: run_filter.bat foto.png laplacian
    echo Esempio con filtro e resize: run_filter.bat foto.png sobel 1024 1024
    exit /b 1
)

if not exist "%EXE%" (
    echo ERRORE: non trovo "%EXE%".
    echo Correggi la variabile EXE con il percorso reale di CudaRuntime2.exe.
    exit /b 1
)

if not exist "%CONVERTER%" (
    echo ERRORE: non trovo "%CONVERTER%".
    echo Copia o ricompila png_pgm_convert.exe dentro questa cartella x64\Release\.
    exit /b 1
)

set INPUT_PNG=%~1

rem --- il secondo argomento e' il filtro SOLO se e' uno dei tre nomi noti;
rem     altrimenti si assume la vecchia sintassi (nessun filtro indicato,
rem     %~2/%~3 sono direttamente larghezza/altezza per il resize) ---
set FILTER=gaussian
set ARG2=%~2
if /i "%ARG2%"=="gaussian" (
    set FILTER=gaussian
    set RESIZE_W=%~3
    set RESIZE_H=%~4
) else if /i "%ARG2%"=="laplacian" (
    set FILTER=laplacian
    set RESIZE_W=%~3
    set RESIZE_H=%~4
) else if /i "%ARG2%"=="sobel" (
    set FILTER=sobel
    set RESIZE_W=%~3
    set RESIZE_H=%~4
) else (
    set RESIZE_W=%~2
    set RESIZE_H=%~3
)

echo.
echo === 1/4: conversione PNG -^> PGM ===
if "%RESIZE_W%"=="" (
    "%CONVERTER%" to_pgm "%INPUT_PNG%" input.pgm
) else (
    if "%RESIZE_H%"=="" (
        echo ERRORE: hai indicato solo la larghezza, serve anche l'altezza.
        echo Uso: run_filter_v2.bat immagine.png larghezza altezza
        exit /b 1
    )
    echo ridimensiono a %RESIZE_W%x%RESIZE_H%...
    "%CONVERTER%" to_pgm "%INPUT_PNG%" input.pgm %RESIZE_W% %RESIZE_H%
)
if errorlevel 1 (
    echo ERRORE nella conversione PNG-^>PGM.
    exit /b 1
)
echo.
echo === 2/4: esecuzione di CudaRuntime2 (filtro: %FILTER%) ===
"%EXE%" input.pgm %FILTER% out_cpu.pgm out_naive.pgm out_shared.pgm out_seg.pgm
if errorlevel 1 (
    echo ERRORE durante l'esecuzione di %EXE%.
    exit /b 1
)

echo.
echo === 3/4: conversione PGM -^> PNG degli output ===
"%CONVERTER%" to_png out_cpu.pgm    out_cpu.png
"%CONVERTER%" to_png out_naive.pgm  out_naive.png
"%CONVERTER%" to_png out_shared.pgm out_shared.png
"%CONVERTER%" to_png out_seg.pgm    out_seg.png

rem echo.
rem echo === 4/4: apertura automatica degli output ===
rem start "" "%CD%\out_cpu.png"
rem start "" "%CD%\out_naive.png"
rem start "" "%CD%\out_shared.png"
rem start "" "%CD%\out_seg.png"

echo.
echo Fatto. File generati: out_cpu.png  out_naive.png  out_shared.png  out_seg.png
endlocal