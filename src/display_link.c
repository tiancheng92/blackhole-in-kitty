#include <CoreGraphics/CoreGraphics.h>
#include <CoreVideo/CoreVideo.h>
#include <libproc.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#pragma clang diagnostic ignored "-Wdeprecated-declarations"

static int window_number(CFDictionaryRef window, CFStringRef key) {
    int value = 0;
    CFNumberRef number = CFDictionaryGetValue(window, key);
    if (number) CFNumberGetValue(number, kCFNumberIntType, &value);
    return value;
}

static CGWindowID window_hint(void) {
    const char *hint = getenv("WINDOWID");
    if (!hint || *hint < '0' || *hint > '9') return kCGNullWindowID;
    char *end;
    unsigned long id = strtoul(hint, &end, hint[0] == '0' && (hint[1] == 'x' || hint[1] == 'X') ? 16 : 10);
    return *end == '\0' && id <= UINT32_MAX ? (CGWindowID)id : kCGNullWindowID;
}

// Without a native WINDOWID, remember the terminal owner's frontmost window at first lookup.
static CGWindowID terminal_window(CGRect *bounds) {
    static CGWindowID window_id = kCGNullWindowID;
    CFArrayRef windows = CGWindowListCopyWindowInfo(window_id ? kCGWindowListOptionIncludingWindow :
        kCGWindowListOptionOnScreenOnly | kCGWindowListExcludeDesktopElements, window_id);
    if (!windows) return kCGNullWindowID;
    CGWindowID found = kCGNullWindowID;
    if (window_id && CFArrayGetCount(windows) == 1) {
        CFDictionaryRef window = CFArrayGetValueAtIndex(windows, 0);
        if (CGRectMakeWithDictionaryRepresentation(CFDictionaryGetValue(window, kCGWindowBounds), bounds))
            found = window_id;
    } else if (!window_id) {
        CGWindowID hint = window_hint();
        for (pid_t pid = getppid(); pid > 1 && !found;) {
            for (CFIndex i = 0; i < CFArrayGetCount(windows); ++i) {
                CFDictionaryRef window = CFArrayGetValueAtIndex(windows, i);
                if (window_number(window, kCGWindowOwnerPID) != pid || window_number(window, kCGWindowLayer) != 0) continue;
                CGWindowID number = window_number(window, kCGWindowNumber);
                if ((!found || number == hint) &&
                    CGRectMakeWithDictionaryRepresentation(CFDictionaryGetValue(window, kCGWindowBounds), bounds)) {
                    found = number;
                    if (!hint || number == hint) break;
                }
            }
            struct proc_bsdinfo process;
            if (proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, &process, sizeof(process)) != sizeof(process)) break;
            pid = process.pbi_ppid;
        }
    }
    CFRelease(windows);
    window_id = found;
    return found;
}

void aster_remember_terminal_window(void) {
    CGRect window;
    terminal_window(&window);
}

CGDirectDisplayID aster_target_display(void) {
    CGDirectDisplayID displays[32], selected = CGMainDisplayID();
    uint32_t count = 0;
    if (CGGetActiveDisplayList(32, displays, &count) != kCGErrorSuccess || count < 2) return selected;
    CGRect window;
    if (!terminal_window(&window)) return selected;
    CGFloat largest = 0;
    for (uint32_t i = 0; i < count; ++i) {
        CGRect overlap = CGRectIntersection(window, CGDisplayBounds(displays[i]));
        if (CGRectIsNull(overlap)) continue;
        CGFloat area = CGRectGetWidth(overlap) * CGRectGetHeight(overlap);
        if (area > largest) {
            largest = area;
            selected = displays[i];
        }
    }
    return selected;
}

static CVReturn pulse(CVDisplayLinkRef link, const CVTimeStamp *now, const CVTimeStamp *out,
                      CVOptionFlags in, CVOptionFlags *flags, void *data) {
    (void)link; (void)now; (void)in; (void)flags;
    // Send the current period's phase offset in units of 10 µs; modes can change on this display.
    double us = (out->flags & kCVTimeStampVideoRefreshPeriodValid) && out->videoTimeScale > 0
        ? (1.e6 / 6.) * out->videoRefreshPeriod / out->videoTimeScale : 1200.;
    uint8_t phase = (uint8_t)(fmin(2500., fmax(1200., us)) / 10.);
    write((int)(intptr_t)data, &phase, 1);
    return kCVReturnSuccess;
}

void *aster_start_display(int fd, CGDirectDisplayID display_id) {
    CVDisplayLinkRef link = NULL;
    if (!display_id || CVDisplayLinkCreateWithCGDisplay(display_id, &link) != kCVReturnSuccess || !link) return NULL;
    if (CVDisplayLinkSetOutputCallback(link, pulse, (void *)(intptr_t)fd) != kCVReturnSuccess ||
        CVDisplayLinkStart(link) != kCVReturnSuccess) {
        CVDisplayLinkRelease(link);
        return NULL;
    }
    return link;
}

void aster_stop_display(void *handle) {
    CVDisplayLinkRef link = (CVDisplayLinkRef)handle;
    CVDisplayLinkStop(link);
    CVDisplayLinkRelease(link);
}
