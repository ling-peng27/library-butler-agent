@echo off
rem ============================================================
rem  图书馆管家 · 命令行版一键启动
rem
rem  用法：
rem      start_cli.bat              启动命令行管家
rem      start_cli.bat --no-vector  只用 BM25（更快）
rem
rem  流程：切到脚本目录 -> 依赖自检 -> 安全备份 -> 启动 main.py
rem
rem  注意：本文件必须使用 CRLF 换行（.gitattributes 已锁定 eol=crlf）。
rem ============================================================

setlocal EnableExtensions DisableDelayedExpansion
chcp 65001 >nul

rem %~dp0 带尾随反斜杠；cd /d 支持跨盘符与含空格路径
cd /d "%~dp0"

title 图书馆管家 · CLI

echo.
echo ============================================================
echo   图书馆管家 · Library-Butler  命令行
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

rem 让中文在控制台正确显示
set "PYTHONIOENCODING=utf-8"

rem ---------- 依赖自检 ----------
%PY% -c "import openai" >nul 2>nul
if errorlevel 1 goto :install_deps
goto :backup

:install_deps
echo [提示] 缺少依赖，正在安装...
%PY% -m pip install -r "requirements.txt"
if errorlevel 1 goto :deps_failed

rem ---------- 安全备份 ----------
:backup
echo [1/2] 正在做数据库安全备份...
%PY% -c "import sys; sys.path.insert(0,'.'); from src.config import get_settings; from src.backup import backup_on_startup; s=get_settings(); r=backup_on_startup(s.db_path, keep=5, tag='cli'); print('  ' + r.describe())"
if errorlevel 1 echo [警告] 备份步骤异常，但继续启动（不影响使用）。

rem ---------- 启动 ----------
echo.
echo [2/2] 正在启动命令行管家...
echo.

rem --no-backup：避免 bat 与 main.py 重复备份
%PY% "main.py" --no-backup %*
set "EXITCODE=%errorlevel%"

echo.
echo 已退出（代码 %EXITCODE%）。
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