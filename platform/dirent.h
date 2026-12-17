/* Minimal dirent for MSVC — FindFirstFile-based. POSIX builds include the
 * system header instead (see cheetah_platform.h). Only the surface the C
 * substrate uses is provided: DIR, opendir/readdir/closedir, d_name. */

#ifndef CHEETAH_DIRENT_WIN32_H
#define CHEETAH_DIRENT_WIN32_H

#include <windows.h>
#include <stdlib.h>
#include <string.h>
#include <stdio.h>

#define DT_UNKNOWN 0
#define DT_FIFO 1
#define DT_CHR 2
#define DT_DIR 4
#define DT_REG 8
#define DT_LNK 10
#define DT_SOCK 12

struct dirent {
    char d_name[FILENAME_MAX];
    int d_type;
};

typedef struct {
    HANDLE handle;
    WIN32_FIND_DATAA find_data;
    struct dirent entry;
    int have_entry;
} DIR;

static DIR *opendir(const char *path) {
    DIR *dir = (DIR *)malloc(sizeof(DIR));
    char pattern[FILENAME_MAX];
    if (dir == NULL || strlen(path) + 3 >= FILENAME_MAX) {
        free(dir);
        return NULL;
    }
    snprintf(pattern, sizeof(pattern), "%s\\*", path);
    memset(&dir->find_data, 0, sizeof(dir->find_data));
    dir->handle = FindFirstFileA(pattern, &dir->find_data);
    if (dir->handle == INVALID_HANDLE_VALUE) {
        /* An empty directory is a valid, immediately-exhausted stream. */
        if (GetLastError() == ERROR_NO_MORE_FILES || GetLastError() == ERROR_FILE_NOT_FOUND) {
            dir->handle = INVALID_HANDLE_VALUE;
            dir->have_entry = 0;
            return dir;
        }
        free(dir);
        return NULL;
    }
    dir->have_entry = 1;
    return dir;
}

static struct dirent *readdir(DIR *dir) {
    if (dir == NULL || !dir->have_entry) {
        return NULL;
    }
    DWORD attributes = dir->find_data.dwFileAttributes;
    snprintf(dir->entry.d_name, sizeof(dir->entry.d_name), "%s",
             dir->find_data.cFileName);
    dir->entry.d_type = (attributes & FILE_ATTRIBUTE_DIRECTORY) ? DT_DIR
                        : (attributes & FILE_ATTRIBUTE_REPARSE_POINT)
                            ? DT_LNK
                            : DT_REG;
    if (!FindNextFileA(dir->handle, &dir->find_data)) {
        dir->have_entry = 0;
    }
    return &dir->entry;
}

static void closedir(DIR *dir) {
    if (dir == NULL) {
        return;
    }
    if (dir->handle != INVALID_HANDLE_VALUE) {
        FindClose(dir->handle);
    }
    free(dir);
}

#endif /* CHEETAH_DIRENT_WIN32_H */
