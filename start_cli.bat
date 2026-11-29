@echo off
chcp 65001 >nul
setlocal EnableExtensions

rem ============================================================
rem  图书馆管家 · 命令行版一键启动
rem  1) 切到脚本所在目录（自动处理路径含空格）
rem  2) 用 SQLite Online Backup API 做一次一致性备份
rem  3) 启动 main.py
rem ============================================================

cd /d "%~dp0"

title 图书馆管家 · CLI

echo.
echo ============================================================
echo   图书馆管家 · Library-Butler  命令行
echo ============================================================
echo   项目目录: %CD%
echo.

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

rem 让中文在控制台正确显示
set "PYTHONIOENCODING=utf-8"

echo [1/2] 正在做数据库安全备份...
%PY% -c "import sys; sys.path.insert(0,'.'); from src.config import get_settings; from src.backup import backup_on_startup; s=get_settings(); r=backup_on_startup(s.db_path, keep=5, tag='cli'); print('  ' + r.describe())"
if errorlevel 1 (
    echo [警告] 备份步骤异常，但继续启动（不影响使用）。
)

echo.
echo [2/2] 正在启动命令行管家...
echo.

%PY% "main.py" --no-backup %*
set "EXITCODE=%errorlevel%"

echo.
echo 已退出（代码 %EXITCODE%）。
pause