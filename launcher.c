// 保留应用进程和 Info.plist，让麦克风授权归属「零一录音」。
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#ifndef PROJECT_DIR
#define PROJECT_DIR ""
#endif

static int enter_project(const char *dir) {
    return dir && *dir && chdir(dir) == 0 && access("main.py", R_OK) == 0 &&
           access(".venv/lib/libpython-launcher.dylib", R_OK) == 0;
}

int main(int argc, char **argv) {
    if (!enter_project(PROJECT_DIR)) {
        char exe[PATH_MAX], resolved[PATH_MAX];
        uint32_t size = sizeof(exe);
        if (_NSGetExecutablePath(exe, &size) || !realpath(exe, resolved)) return 1;
        for (int i = 0; i < 4; ++i) {
            char *slash = strrchr(resolved, '/');
            if (!slash) return 1;
            *slash = '\0';
        }
        if (!enter_project(resolved)) {
            fprintf(stderr, "找不到运行环境，请在项目中重新运行 bash setup_mac.sh\n");
            return 1;
        }
    }

    void *lib = dlopen("./.venv/lib/libpython-launcher.dylib", RTLD_NOW | RTLD_GLOBAL);
    int (*python_main)(int, char **) = lib ? dlsym(lib, "Py_BytesMain") : NULL;
    if (!python_main) {
        fprintf(stderr, "无法加载 Python: %s\n", dlerror());
        return 1;
    }
    char *python = NULL;
    char cwd[PATH_MAX];
    if (!getcwd(cwd, sizeof(cwd)) || asprintf(&python, "%s/.venv/bin/python", cwd) < 0)
        return 1;
    unsetenv("__PYVENV_LAUNCHER__");
    char **args = calloc(argc + 4, sizeof(char *));
    if (!args) return 1;
    args[0] = python;
    args[1] = "-E";
    args[2] = "main.py";
    for (int i = 1; i < argc; ++i) args[i + 2] = argv[i];
    return python_main(argc + 2, args);
}
