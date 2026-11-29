@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  图书馆管家 · Web 可视化界面一键启动
rem  1) 切到脚本所在目录（自动处理路径含空格）
rem  2) 用 SQLite Online Backup API 做一次一致性备份
rem  3) 启动 Streamlit 并自动打开浏览器
rem ============================================================

rem %~dp0 带尾随反斜杠；cd /d 支持跨盘符切换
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
where python >nul 2>nul && set "PY=python"
if not defined PY (
    where py >nul 2>nul && set "PY=py -3"
)
if not defined PY (
    echo [错误] 没找到 Python。请先安装 Python 3.10+ 并加入 PATH。
    echo.
    pause
    exit /b 1
)

rem ---------- 依赖自检 ----------
%PY% -c "import streamlit" >nul 2>nul
if errorlevel 1 (
    echo [提示] 缺少依赖，正在安装...
    %PY% -m pip install -r "requirements.txt"
    if errorlevel 1 (
        echo [错误] 依赖安装失败，请手动执行: pip install -r requirements.txt
        pause
        exit /b 1
    )
)

rem ---------- 安全备份 ----------
echo [1/2] 正在做数据库安全备份...
%PY% -c "import sys; sys.path.insert(0,'.'); from src.config import get_settings; from src.backup import backup_on_startup; s=get_settings(); r=backup_on_startup(s.db_path, keep=5, tag='web'); print('  ' + r.describe())"
if errorlevel 1 (
    echo [警告] 备份步骤异常，但继续启动（不影响使用）。
)

echo.
echo [2/2] 正在启动 Web 界面...
echo       浏览器会自动打开；关闭本窗口即可停止服务。
echo.

rem 预置 Streamlit 凭据文件，跳过首次运行的邮箱询问
%PY% -c "import os,pathlib; p=pathlib.Path(os.path.expanduser('~/.streamlit/credentials.toml')); p.parent.mkdir(parents=True,exist_ok=True); p.exists() or p.write_text('[general]\nemail = \"\"\n', encoding='utf-8')"
set "STREAMLIT_BROWSER_GATHER_USAGE_STATS=false"
%PY% -m streamlit run "web_app.py" --server.headless=false --server.fileWatcherType=none

echo.
echo 服务已停止。
pause