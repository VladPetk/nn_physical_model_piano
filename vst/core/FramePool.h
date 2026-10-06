// A few worker threads that share one frame's notes with the audio thread: run(count, fn) calls fn(0..count-1) on
// the workers and the caller, and returns when all are done. Each note renders into its own buffers, so the order
// does not matter and the result is the same as single-threaded.
#pragma once
#include <atomic>
#include <xmmintrin.h>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pn {

class FramePool {
public:
  ~FramePool() { stop(); }
  void start(int workers) {
    stop();
    quit_ = false;
    for (int i = 0; i < workers; ++i) threads_.emplace_back([this] { loop(); });
  }
  void stop() {
    {
      std::lock_guard<std::mutex> lk(m_);
      quit_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : threads_) t.join();
    threads_.clear();
  }
  int workers() const { return int(threads_.size()); }
  void run(int count, const std::function<void(int)>& fn) {
    if (threads_.empty() || count < 2) {
      for (int i = 0; i < count; ++i) fn(i);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(m_);
      fn_ = &fn;
      count_ = count;
      done_.store(0);
      next_.store(0, std::memory_order_release);
      ++gen_;
    }
    cv_.notify_all();
    work();
    while (done_.load(std::memory_order_acquire) < count) std::this_thread::yield();
  }

private:
  void work() {
    while (true) {
      const int i = next_.fetch_add(1, std::memory_order_acq_rel);
      if (i >= count_) break;
      (*fn_.load(std::memory_order_acquire))(i);
      done_.fetch_add(1, std::memory_order_acq_rel);
    }
  }
  void loop() {
    _mm_setcsr(_mm_getcsr() | 0x8040);  // flush denormals to zero (FTZ, DAZ), as the audio thread does
    uint64_t seen = 0;
    while (true) {
      {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return gen_ != seen; });
        seen = gen_;
        if (quit_) return;
      }
      work();
    }
  }
  std::vector<std::thread> threads_;
  std::mutex m_;
  std::condition_variable cv_;
  uint64_t gen_ = 0;
  bool quit_ = false;
  std::atomic<const std::function<void(int)>*> fn_{nullptr};
  std::atomic<int> count_{0};
  std::atomic<int> next_{1 << 30}, done_{0};
};

}  // namespace pn
