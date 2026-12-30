@echo off
rem Build the plugin's self-written native bridges (x64, Windows, MinGW-w64 g++):
rem   ..\qg_dlssg_native.dll      DLSSG frame generation (NGX Feature 11)
rem   ..\qg_dlss_sr_native.dll    DLSS Super Resolution (NGX Feature 1)
rem Requirements: MinGW-w64 GCC with Windows/D3D12 headers and import libraries.
rem Note: keep this directory on an ASCII-only path (MinGW link step dislikes
rem non-ASCII paths); the output DLLs contain no NVIDIA binaries.
setlocal
cd /d "%~dp0"
g++ -O2 -std=c++17 -shared -static -o ..\qg_dlssg_native.dll qg_dlssg_native.cpp ^
    -ld3d12 -ldxgi -ldxguid -lole32 -ladvapi32 -luuid
if errorlevel 1 exit /b 1
echo Built ..\qg_dlssg_native.dll
g++ -O2 -std=c++17 -shared -static -o ..\qg_dlss_sr_native.dll qg_dlss_sr_native.cpp ^
    -ld3d12 -ldxgi -ldxguid -lole32 -ladvapi32 -luuid
if errorlevel 1 exit /b 1
echo Built ..\qg_dlss_sr_native.dll
endlocal
