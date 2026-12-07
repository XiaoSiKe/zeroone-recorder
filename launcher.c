// 语音悬浮窗 macOS 原生启动器
// 作用：定位 .app 所在的项目目录，然后 exec 虚拟环境中的 python 运行 main.py
// 新版 macOS Gatekeeper 不允许 .app 的可执行文件是纯脚本，故用原生二进制。
#include <mach-o/dyld.h>
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

int main(void) {
    char exe[4096];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        return 1;
    }
    char *resolved = realpath(exe, NULL);
    if (resolved == NULL) {
        return 1;
    }
    // resolved = <项目目录>/语音悬浮窗.app/Contents/MacOS/launcher
    char *macos_dir = dirname(resolved);           // .../Contents/MacOS
    char *contents_dir = dirname(macos_dir);       // .../Contents
    char *app_dir = dirname(contents_dir);         // .../语音悬浮窗.app
    char *project_dir = dirname(app_dir);          // 项目目录

    char python_path[8192];
    char main_path[8192];
    snprintf(python_path, sizeof(python_path), "%s/.venv/bin/python", project_dir);
    snprintf(main_path, sizeof(main_path), "%s/main.py", project_dir);

    chdir(project_dir);
    execl(python_path, python_path, main_path, (char *)NULL);
    perror("启动失败");
    return 1;
}
