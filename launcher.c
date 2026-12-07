// 零一录音 macOS 原生启动器
// 作用：定位项目目录，然后 exec 虚拟环境中的 python 运行 main.py
// 优先使用编译期写入的绝对路径（.app 可随意移动），找不到再按 .app 相对位置解析。
// 新版 macOS Gatekeeper 不允许 .app 的可执行文件是纯脚本，故用原生二进制。
#include <mach-o/dyld.h>
#include <libgen.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

#ifndef PROJECT_DIR
#define PROJECT_DIR ""
#endif

static int try_exec(const char *project_dir) {
    char python_path[8192];
    char main_path[8192];
    snprintf(python_path, sizeof(python_path), "%s/.venv/bin/python", project_dir);
    snprintf(main_path, sizeof(main_path), "%s/main.py", project_dir);
    if (access(python_path, X_OK) != 0 || access(main_path, R_OK) != 0) {
        return 0;
    }
    chdir(project_dir);
    execl(python_path, python_path, main_path, (char *)NULL);
    return 1;
}

int main(void) {
    // 1) 编译期写入的绝对路径（.app 移到任何位置都能找到项目）
    if (PROJECT_DIR[0] != '\0' && try_exec(PROJECT_DIR)) {
        return 0;
    }

    // 2) 回退：按 .app 所在位置向上解析项目目录
    char exe[4096];
    uint32_t size = sizeof(exe);
    if (_NSGetExecutablePath(exe, &size) != 0) {
        return 1;
    }
    char *resolved = realpath(exe, NULL);
    if (resolved == NULL) {
        return 1;
    }
    // resolved = <项目目录>/<应用名>.app/Contents/MacOS/launcher
    char *macos_dir = dirname(resolved);           // .../Contents/MacOS
    char *contents_dir = dirname(macos_dir);       // .../Contents
    char *app_dir = dirname(contents_dir);         // .../*.app
    char *project_dir = dirname(app_dir);          // 项目目录

    if (try_exec(project_dir)) {
        return 0;
    }
    perror("启动失败");
    return 1;
}
