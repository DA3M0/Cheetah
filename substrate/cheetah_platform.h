#ifndef CHEETAH_PLATFORM_H
#define CHEETAH_PLATFORM_H

/* The single home of every platform difference in the C substrate: the
 * call sites use the platform_* wrappers only, so a new platform is a new
 * branch in this header — the business logic never carries #ifdefs. */

#include <stdio.h>

#ifdef _WIN32

#include <windows.h>
#include <direct.h>
#include <io.h>
#include <fcntl.h>
#include <malloc.h>
#include <stdlib.h>
#define strtok_r strtok_s
#include <sys/stat.h>
#include <time.h>
#include "platform/dirent.h"

typedef __int64 platform_off_t;

/* Opens a file read-only in binary mode; returns a CRT fd or -1. */
static inline void *platform_aligned_alloc(size_t alignment, size_t size) {
    return _aligned_malloc(size, alignment);
}

static inline void platform_aligned_free(void *pointer) {
    _aligned_free(pointer);
}

static inline int platform_open_ro(const char *path) {
    return _open(path, _O_RDONLY | _O_BINARY);
}

static inline void platform_close(int fd) {
    _close(fd);
}

/* Read-only mapping of an open fd; NULL on failure. The view stays valid
 * until platform_munmap_read. */
static inline void *platform_mmap_read(int fd, size_t length) {
    HANDLE handle = (HANDLE)_get_osfhandle(fd);
    if (handle == INVALID_HANDLE_VALUE || handle == NULL) {
        return NULL;
    }
    HANDLE mapping = CreateFileMappingA(handle, NULL, PAGE_READONLY, 0, 0,
                                        NULL);
    if (mapping == NULL) {
        return NULL;
    }
    void *view = MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, length);
    CloseHandle(mapping);
    return view;
}

static inline void platform_munmap_read(void *view, size_t length) {
    (void)length;
    UnmapViewOfFile(view);
}

/* 1 when fd is a regular file with a positive size. */
static inline int platform_fstat_regular(int fd, long long *size_out) {
    struct _stat status;
    if (_fstat(fd, &status) != 0) {
        return 0;
    }
    *size_out = (long long)status.st_size;
    return (status.st_mode & _S_IFREG) != 0 && status.st_size > 0;
}

static inline int platform_file_exists(const char *path) {
    return _access(path, 0) == 0;
}

static inline int platform_mkdir(const char *path) {
    return _mkdir(path) == 0 || errno == EEXIST ? 0 : -1;
}

static inline int platform_fsync_file(FILE *file) {
    return _commit(_fileno(file)) == 0 ? 0 : -1;
}

static inline platform_off_t platform_ftello(FILE *file) {
    return _ftelli64(file);
}

/* Monotonic timestamp into a timespec (seconds + nanoseconds). */
static inline void platform_monotonic(struct timespec *ts) {
    static LARGE_INTEGER frequency;
    LARGE_INTEGER counter;
    if (frequency.QuadPart == 0) {
        QueryPerformanceFrequency(&frequency);
    }
    QueryPerformanceCounter(&counter);
    ts->tv_sec = (time_t)(counter.QuadPart / frequency.QuadPart);
    ts->tv_nsec = (long)(((counter.QuadPart % frequency.QuadPart) *
                          1000000000LL) /
                         frequency.QuadPart);
}

#else

#include <errno.h>
#include <fcntl.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

typedef off_t platform_off_t;

static inline void *platform_aligned_alloc(size_t alignment, size_t size) {
    void *pointer = NULL;
    return posix_memalign(&pointer, alignment, size) == 0 ? pointer : NULL;
}

static inline void platform_aligned_free(void *pointer) {
    free(pointer);
}

static inline int platform_open_ro(const char *path) {
    return open(path, O_RDONLY);
}

static inline void platform_close(int fd) {
    close(fd);
}

static inline void *platform_mmap_read(int fd, size_t length) {
    void *view = mmap(NULL, length, PROT_READ, MAP_PRIVATE, fd, 0);
    return view == MAP_FAILED ? NULL : view;
}

static inline void platform_munmap_read(void *view, size_t length) {
    munmap(view, length);
}

static inline int platform_fstat_regular(int fd, long long *size_out) {
    struct stat status;
    if (fstat(fd, &status) != 0) {
        return 0;
    }
    *size_out = (long long)status.st_size;
    return S_ISREG(status.st_mode) && status.st_size > 0;
}

static inline int platform_mkdir(const char *path) {
    return mkdir(path, 0755) == 0 || errno == EEXIST ? 0 : -1;
}

static inline int platform_file_exists(const char *path) {
    return access(path, F_OK) == 0;
}

static inline int platform_fsync_file(FILE *file) {
    return fsync(fileno(file)) == 0 ? 0 : -1;
}

static inline platform_off_t platform_ftello(FILE *file) {
    return ftello(file);
}

static inline void platform_monotonic(struct timespec *ts) {
    clock_gettime(CLOCK_MONOTONIC, ts);
}

#endif

typedef enum {
    PLATFORM_PATH_MISSING = 0,
    PLATFORM_PATH_DIR = 1,
    PLATFORM_PATH_FILE = 2
} platform_path_kind;

/* Classifies a path: directory / regular file / missing. POSIX resolves
 * symlinks one hop (lstat then stat); Win32 GetFileAttributes resolves
 * them by default — the same observable behavior. */
static inline platform_path_kind platform_path_kind_of(const char *path) {
#ifdef _WIN32
    DWORD attributes = GetFileAttributesA(path);
    if (attributes == INVALID_FILE_ATTRIBUTES) {
        return PLATFORM_PATH_MISSING;
    }
    return (attributes & FILE_ATTRIBUTE_DIRECTORY) ? PLATFORM_PATH_DIR
                                                   : PLATFORM_PATH_FILE;
#else
    struct stat status;
    if (lstat(path, &status) != 0) {
        return PLATFORM_PATH_MISSING;
    }
    if (S_ISLNK(status.st_mode) &&
        stat(path, &status) != 0) {
        return PLATFORM_PATH_MISSING;
    }
    return S_ISDIR(status.st_mode) ? PLATFORM_PATH_DIR : PLATFORM_PATH_FILE;
#endif
}


#endif /* CHEETAH_PLATFORM_H */
