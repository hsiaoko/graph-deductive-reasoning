#pragma once

#ifdef GAR_DEBUG_SIGNALS
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>

namespace gar_apps {

inline void DebugSignalHandler(int signal_number) {
  void* frames[64];
  const int count = backtrace(frames, 64);
  backtrace_symbols_fd(frames, count, STDERR_FILENO);
  _Exit(128 + signal_number);
}

inline void InstallDebugSignalHandler() {
  signal(SIGSEGV, DebugSignalHandler);
  signal(SIGBUS, DebugSignalHandler);
  signal(SIGILL, DebugSignalHandler);
  signal(SIGFPE, DebugSignalHandler);
  signal(SIGABRT, DebugSignalHandler);
}

}  // namespace gar_apps
#endif
