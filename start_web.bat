@echo off
rem ============================================================
rem  图书馆管家 · Web 可视化界面一键启动
rem
rem  用法：
rem      start_web.bat              启动你自己的真实库
rem      start_web.bat --demo       启动纯虚构演示库（无隐私风险，适合截图）
rem      start_web.bat --db 路径    指定其它库
rem
rem  流程：切到脚本目录 -> 依赖自检 -> 安全备份 -> 启动 Streamlit
rem
rem  注意：本文件必须使用 CRLF 换行（.gitattributes 已锁定 eol=crlf）。
rem        若用 LF 换行，cmd.exe 会把多行拼接解析，导致脚本异常。
rem ============================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

rem 让 Python 输出用 UTF-8，避免 chcp 65001 下中文乱码
set "PYTHONIOENCODING=utf-8"

rem %~dp0 带尾随反斜杠；cd /d 支持跨盘符与含空格路径
cd /d "%~dp0"

title 图书馆管家 · Web

echo.
echo ============================================================
echo   图书馆管家 · Library-Butler  Web 界面
echo ============================================================
echo   项目目录: %CD%
echo.

rem ---------- 找 Python ----------
set "PY="
where python >nul 2>nul
if not errorlevel 1 set "PY=python"
if not defined PY (
    where py >nul 2>nul
    if not errorlevel 1 set "PY=py -3"
)
if not defined PY goto :no_python

rem ---------- 依赖自检 ----------
%PY% -c "import streamlit" >nul 2>nul
if errorlevel 1 goto :install_deps
goto :parse_args

:install_deps
echo [提示] 缺少依赖，正在安装...
%PY% -m pip install -r "requirements.txt"
if errorlevel 1 goto :deps_failed
goto :parse_args

rem ---------- 解析 --demo ----------
:parse_args
set "DEMO=0"
set "STREAMLIT_ARGS=%*"
for %%A in (%*) do (
    if /I "%%~A"=="--demo" set "DEMO=1"
)
if "%DEMO%"=="1" goto :demo_mode
goto :real_mode

rem ---------- 演示模式 ----------
:demo_mode
echo [模式] 演示库（纯虚构数据，无隐私风险）
if exist "data\demo.db" goto :demo_ready
echo [准备] 未发现演示库，正在生成纯虚构 Demo 数据...
%PY% "scripts\seed_demo.py"
if errorlevel 1 goto :seed_failed
:demo_ready
set "LB_DEMO=1"
set "STREAMLIT_ARGS=-- --demo"
echo [1/2] 演示库无需备份，跳过。
goto :launch

rem ---------- 真实库模式 ----------
:real_mode
echo [模式] 真实库
echo [1/2] 正在做数据库安全备份...
%PY% -c "import sys; sys.path.insert(0,'.'); from src.config import get_settings; from src.backup import backup_on_startup; s=get_settings(); r=backup_on_startup(s.db_path, keep=5, tag='web'); print('  ' + r.describe())"
if errorlevel 1 echo [警告] 备份步骤异常，但继续启动（不影响使用）。
goto :launch

rem ---------- 启动 ----------
:launch
echo.
echo [2/2] 正在启动 Web 界面...
echo       浏览器会自动打开；关闭本窗口即可停止服务。
echo.

rem 预置 Streamlit 凭据文件，跳过首次运行的邮箱询问
%PY% -c "import os,pathlib; p=pathlib.Path(os.path.expanduser('~/.streamlit/credentials.toml')); p.parent.mkdir(parents=True,exist_ok=True); p.exists() or p.write_text('[general]\nemail = \"\"\n', encoding='utf-8')" >nul 2>nul
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"

%PY% -m streamlit run "web_app.py" --server.headless=false --server.fileWatcherType=none %STREAMLIT_ARGS%

echo.
echo 服务已停止。
pause
goto :eof

rem ---------- 错误出口 ----------
:no_python
echo [错误] 没找到 Python。请先安装 Python 3.10+ 并加入 PATH。
echo.
pause
exit /b 1

:deps_failed
echo [错误] 依赖安装失败，请手动执行: pip install -r requirements.txt
echo.
pause
exit /b 1

:seed_failed
echo [错误] 演示库生成失败。
echo.
pause
exit /b 1