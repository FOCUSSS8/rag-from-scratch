import sys, time
from pathlib import Path 
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from llm.breaker import CircuitBreaker

# 模拟一个挂掉的云 API
def fake_broken_api():
    raise TimeoutError("云端超时了! 429 Too Many Requests")

if __name__ == "__main__":
    cb = CircuitBreaker(failure_threshold=3, recovery_timeout=2) # 设为2秒方便测试

    print("--- 第一次调用 (正常触发报错)  ---")
    try:
        cb.call(fake_broken_api)
    except Exception as e:
        print(f"捕获异常: {e}")

    print("\n--- 触发熔断连续调用 3 次 ---")
    for i in range(3):
        try:
            cb.call(fake_broken_api)
        except Exception as e:
            print(f"第 {i+1} 次调用异常: {e}")

    print("\n--- 再次调用 (直接拦截, 不再发请求)  ---")
    try:
        cb.call(fake_broken_api)
    except Exception as e:
        print(f"被拦截: {e}")

    print("\n等待 3 秒冷却时间...")
    time.sleep(3)

    print("\n--- 冷却结束, 再次调用 (进入半开状态) ---")
    try:
        cb.call(fake_broken_api)
    except Exception as e:
        print(f"半开试探失败: {e}")