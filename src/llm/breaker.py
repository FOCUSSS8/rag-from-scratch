import time
from enum import Enum 

class State(Enum):
    CLOSED = "CLOSED"
    OPEN = "OPEN"
    HALF_OPEN = "HALF_OPEN"

class CircuitBreaker:
    def __init__(self, failure_threshold=3, recovery_timeout=10):
        self.failure_threshold = failure_threshold # 连续失败几次触发熔断
        self.recovery_timeout = recovery_timeout # 冷却时间 (秒)

        self.state = State.CLOSED
        self.failure_count = 0
        self.last_failure_time = 0

    def call(self, func, *args, **kwargs):
        """包装你要执行的方法 (比如 LLM 生成) """

        # 1. 如果当前是 OPEN 状态
        if self.state == State.OPEN:
            if time.time() - self.last_failure_time > self.recovery_timeout:
                # 冷却时间到了, 进入半开状态试探
                self.state = State.HALF_OPEN
                print(f"🟡 [熔断器] 冷却结束, 进入 HALF_OPEN 试探状态...")
            else:
                raise Exception(f"🔴 [熔断器] 处于 OPEN 状态, 直接拦截请求! 还需等待 {self.recovery_timeout - (time.time() - self.last_failure_time):.1f} 秒。")

        # 2. 执行真实的方法
        try:
            result = func(*args, **kwargs)

            # 如果成功了, 且当前是半开状态, 说明下游恢复了
            if self.state == State.HALF_OPEN:
                self.state = State.CLOSED
                self.failure_count = 0
                print("🟢 [熔断器] 试探成功, 恢复 CLOSED 状态。")

            return result
            
        except Exception as e:
            # 3. 如果执行报错了 (比如 429 或超时)
            self.failure_count += 1
            self.last_failure_time = time.time()

            if self.state == State.HALF_OPEN or self.failure_count >= self.failure_threshold:
                self.state = State.OPEN
                print(f"🔴 [熔断器] 失败次数达阈值过试探失败, 进入 OPEN 状态! 拦截后续请求。")

            raise e # 把异常抛出去, 让上层的降级链处理