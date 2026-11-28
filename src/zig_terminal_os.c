// 终端协议由 Zig 处理。POSIX 终端、信号与单调时钟通过本机 libc 调用。
#ifdef __linux__
#define _DEFAULT_SOURCE 1
#define _POSIX_C_SOURCE 200809L
#endif
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/select.h>
#include <sys/time.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>

static const int signals[] = {SIGWINCH, SIGTERM, SIGHUP, SIGINT};
static struct sigaction old_actions[4];
static volatile sig_atomic_t quit, resize_pending;
static struct termios saved;
static int output = -1, installed;

static void notice(int signal) {
    if (signal == SIGWINCH) resize_pending = 1;
    else quit = 1;
}

int bh_term_open(void) {
    if (!isatty(0) || !isatty(1) || tcgetattr(0, &saved) < 0) return -1;
    char path[1024];
    if (ttyname_r(1, path, sizeof(path)) != 0) return -1;
    output = open(path, O_WRONLY | O_NONBLOCK | O_NOCTTY | O_CLOEXEC);
    if (output < 0) return -1;
    quit = resize_pending = 0;
    struct sigaction action = {.sa_handler = notice};
    sigemptyset(&action.sa_mask);
    for (installed = 0; installed < 4; ++installed)
        if (sigaction(signals[installed], &action, &old_actions[installed]) < 0) goto fail;
    struct termios raw = saved;
    cfmakeraw(&raw);
    if (tcsetattr(0, TCSANOW, &raw) == 0) return output;
fail:
    while (installed) { --installed; sigaction(signals[installed], &old_actions[installed], NULL); }
    close(output);
    output = -1;
    return -1;
}

void bh_term_restore(void) {
    int rc;
    do { rc = tcsetattr(0, TCSANOW, &saved); } while (rc < 0 && errno == EINTR);
#ifdef __APPLE__
    if (rc == 0 && (saved.c_lflag & ICANON) && !(saved.c_lflag & PENDIN)) {
        // Darwin 返回规范模式时置 PENDIN；查询队列完成重新处理，保留用户预输入。
        int available;
        (void)ioctl(0, FIONREAD, &available);
    }
#endif
    while (installed) { --installed; sigaction(signals[installed], &old_actions[installed], NULL); }
    close(output);
    output = -1;
}
void bh_term_flush(void) { tcflush(output, TCOFLUSH); }
int bh_term_signals(void) {
    if (quit) return 2;
    if (resize_pending) { resize_pending = 0; return 1; }
    return 0;
}
int bh_term_size(uint16_t values[4]) {
    struct winsize w;
    if (ioctl(1, TIOCGWINSZ, &w) < 0) return -1;
    values[0] = w.ws_col; values[1] = w.ws_row;
    values[2] = w.ws_xpixel; values[3] = w.ws_ypixel;
    return 0;
}
uint64_t bh_term_now(void) {
#ifdef __APPLE__
    return clock_gettime_nsec_np(CLOCK_UPTIME_RAW);
#else
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
#endif
}
void bh_term_sleep(uint64_t ns) {
    struct timespec t = {ns / 1000000000, ns % 1000000000};
    while (nanosleep(&t, &t) && errno == EINTR) {}
}
// poll 使用毫秒整数，pselect 在高刷新率下保留亚毫秒相位。
int bh_term_wait(int pulse, int want_write, uint64_t ns) {
    fd_set rd, wr;
    FD_ZERO(&rd); FD_ZERO(&wr); FD_SET(0, &rd);
    int high = 0;
    if (pulse >= 0) { if (pulse >= FD_SETSIZE) return -1; FD_SET(pulse, &rd); high = pulse; }
    if (want_write) { if (output >= FD_SETSIZE) return -1; FD_SET(output, &wr); if (output > high) high = output; }
    struct timespec ts = {ns / 1000000000, ns % 1000000000};
    int n = pselect(high + 1, &rd, &wr, NULL, &ts, NULL);
    if (n < 0) return errno == EINTR ? 0 : -1;
    return (FD_ISSET(0,&rd) ? 1 : 0) | (pulse >= 0 && FD_ISSET(pulse,&rd) ? 2 : 0)
         | (want_write && FD_ISSET(output,&wr) ? 4 : 0);
}
ssize_t bh_term_read(int fd, void *data, size_t len) {
    for (;;) {
        ssize_t n = read(fd, data, len);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}
ssize_t bh_term_write(int fd, const void *data, size_t len) {
    for (;;) {
        ssize_t n = write(fd, data, len);
        if (n < 0 && errno == EINTR) continue;
        return n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK) ? 0 : n;
    }
}
int bh_term_pipe(int pair[2]) {
    if (pipe(pair) < 0) return -1;
    if (fcntl(pair[1], F_SETFL, O_NONBLOCK) >= 0) return 0;
    close(pair[0]); close(pair[1]); return -1;
}

#ifdef __APPLE__
void *bh_term_map(size_t size, char name[32], size_t *capacity) {
    uint64_t id;
    arc4random_buf(&id, sizeof(id));
    snprintf(name,32,"/bh-%016llx",(unsigned long long)id);
    int fd = shm_open(name, O_CREAT | O_EXCL | O_RDWR, 0600);
    if (fd < 0) return NULL;
    size_t page = (size_t)getpagesize();
    *capacity = (size + page - 1) / page * page;
    void *mem = MAP_FAILED;
    if (ftruncate(fd,(off_t)*capacity) == 0)
        mem = mmap(NULL,*capacity,PROT_READ | PROT_WRITE,MAP_SHARED,fd,0);
    close(fd);
    if (mem == MAP_FAILED) { shm_unlink(name); return NULL; }
    return mem;
}
#endif
