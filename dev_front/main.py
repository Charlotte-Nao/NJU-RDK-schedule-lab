import os
import signal
import subprocess
import threading
import time
from pathlib import Path

import gradio as gr
import yaml

from frontend.utils import llm_maze_infer, llm_infer_validate

# ================= 全局配置加载区 =================
api_key_ = None
BASE_DIR = Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config" / "app_config.yaml"

with CONFIG_PATH.open("r", encoding="utf-8") as f:
    APP_CONFIG = yaml.safe_load(f)

LLM_CONFIG = APP_CONFIG.get("llm", {})
WEB_CONFIG = APP_CONFIG.get("web", {})
RUNTIME_CONFIG = APP_CONFIG.get("runtime", {})
# =================================================

def main():
    title = WEB_CONFIG.get(
        "title_html",
        "<center><h1>Aliyun LLM Maze Show </h1></center>",
    )
    parse_result_path = str(BASE_DIR / "parse_res.txt")
    ros_launch_command = RUNTIME_CONFIG.get(
        "ros_launch_command",
        ["ros2", "launch", "line_follower_aliyun", "line_follower_maze.launch.py"],
    )
    api_key_prefix = LLM_CONFIG.get("api_key_prefix", "sk-")

    # 用于保存 ROS 进程对象
    ros_proc: subprocess.Popen | None = None
    
    # 状态锁，防止多次点击导致重复清理
    is_shutting_down = False 

    def api_key_confirm(api_key):
        time.sleep(0.2)
        if api_key and api_key.startswith(api_key_prefix):
            global api_key_
            api_key_ = api_key.strip()
            return "验证成功"
        return f"验证失败：API Key 不能为空，且通常应以 {api_key_prefix} 开头"

    def launch_ros():
        threading.Thread(target=exit_and_run_ros, daemon=True).start()
        return gr.update(visible=True), gr.update(visible=True)

    def exit_and_run_ros():
        nonlocal ros_proc
        try:
            print("Starting ROS process...")
            print("ROS command:", ros_launch_command)
            with subprocess.Popen(ros_launch_command, start_new_session=True) as proc:
                ros_proc = proc
                proc.wait()
        except subprocess.CalledProcessError as e:
            print(f"Failed to launch ROS: {e}")
        except Exception as e:
            print(f"Unexpected error: {e}")

    # ================= 核心：抽取统一的清理函数 =================
    def perform_cleanup():
        nonlocal ros_proc
        print("\n=== 开始执行停车与进程清理流程 ===")
        
        # 1. 第一步：精准击杀发布 cmd_vel 的业务节点
        print("1. 正在剥夺业务节点控制权...")
        try:
            os.system("pkill -9 -f GetLineCoordinate")
            os.system("pkill -9 -f line_follower")
            time.sleep(0.5)
            print("业务控制节点已强杀，停止发送旧指令。")
        except Exception as e:
            print(f"击杀业务节点时发生异常: {e}")

        # 2. 第二步：发送绝对停车指令
        print("2. 发送停车指令...")
        try:
            # 缩短 timeout 为 3.5秒，捕获 TimeoutExpired 使其不再报错
            subprocess.run(
                ["ros2", "topic", "pub", "--once", "--keep-alive", "2", "/cmd_vel",
                 "geometry_msgs/msg/Twist",
                 "{linear: {x: 0.0, y: 0.0, z: 0.0}, angular: {x: 0.0, y: 0.0, z: 0.0}}"],
                timeout=3.5
            )
            print("停车指令已发送。")
        except subprocess.TimeoutExpired:
            # 正常现象：--keep-alive 维持了2秒后 ROS 退出较慢导致的超时，直接忽略
            print("停车指令已发送且保持了2秒，车轮已停稳。")
        except Exception as e:
            print(f"发送停车指令时出现异常: {e}")

        # 3. 第三步：关闭 Python 子进程组
        print("3. 正在关闭主 ROS 进程组 (Launch)...")
        if ros_proc is not None and ros_proc.poll() is None:
            try:
                pgid = os.getpgid(ros_proc.pid)
                os.killpg(pgid, signal.SIGINT)
                print(f"已向主进程组 {pgid} 发送 SIGINT 信号，等待退出...")
                ros_proc.wait(timeout=2)
            except Exception:
                pass
            finally:
                ros_proc = None
        
        # 4. 第四步：核弹级强制清场 (专门针对 Hobot / OriginBot 体系)
        print("4. 执行底层强制清场，抹除所有孤儿进程...")
        try:
            # 定义所有需要被无差别清除的进程关键词
            kill_targets = [
                "originbot_base",             # 底盘电机节点
                "hobot_",                     # 涵盖 hobot_usb_cam, hobot_codec, hobot_shm
                "websocket",                  # 图传节点
                "static_transform_publisher", # TF树残留节点
                "'ros2 launch'"               # 任何残留的 launch 进程
            ]
            
            for target in kill_targets:
                os.system(f"pkill -9 -f {target}")
            
            # 清理 ROS 2 守护进程缓存，防止下次启动报的话题冲突
            print("正在清理 ROS 2 DDS 网络发现缓存...")
            os.system("ros2 daemon stop")
            os.system("pkill -9 -f _ros2_daemon")
            
            time.sleep(1.0)
            print("所有 ROS 残留进程已被彻底抹除！环境已纯净。")
        except Exception as e:
            print(f"执行强杀清场时发生异常: {e}")
            
        print("=== 清理流程执行完毕，准备关闭 Web 服务 ===\n")
    # ================= 核心：按钮触发的关闭逻辑 =================
    def stop_car_and_ros():
        nonlocal is_shutting_down
        if is_shutting_down:
            return "正在关机中...", gr.update(), gr.update()
        is_shutting_down = True

        def delayed_shutdown():
            perform_cleanup()
            print("准备完全关闭当前 Web 服务程序...")
            # 等待 1 秒，确保前端能收到下面的文本提示不至于报错 Connection Error
            time.sleep(1.0)
            os._exit(0) # 瞬间强制干掉当前的 Python 进程，彻底关闭网页本身

        # 启动后台线程执行关机，不阻塞 UI 给用户的反馈
        threading.Thread(target=delayed_shutdown, daemon=True).start()
        
        return "系统正在停车并关闭（请查看终端），网页即将断开...", gr.update(visible=False), gr.update(visible=False)

    def get_turns(cross1, cross2, cross3):
        cmd_dict = {"Left": "左转", "Right": "右转", "Straight": "直行"}
        input_text = "请在第一个路口{}，第二个路口{}，第三个路口{}".format(
            cmd_dict[cross1], cmd_dict[cross2], cmd_dict[cross3]
        )

        global api_key_
        if not api_key_:
            return "请先填写并确认阿里云百炼 API Key", gr.update(visible=False)

        res_str = llm_maze_infer(input_text, api_key_)
        try:
            parse_path = Path(parse_result_path)
            parse_path.parent.mkdir(parents=True, exist_ok=True)
            with parse_path.open("w", encoding="utf-8") as f:
                f.write(res_str)
            print(f"finish writing: {parse_path}")
        except Exception as e:
            return f"写入解析结果失败：{e}", gr.update(visible=False)

        if llm_infer_validate(parse_result_path):
            return "填入模板（如下文字将输入给阿里云百炼大模型）:\n{}".format(input_text), gr.update(visible=True)
        return "解析失败：请检查模型输出格式是否为“路口编号-动作编号”", gr.update(visible=False)

    with gr.Blocks() as demo:
        gr.Markdown(title)

        api_key_box = gr.Textbox(label=WEB_CONFIG.get("api_key_label", "请在这里输入阿里云百炼 API Key"))
        api_key_btn = gr.Button("确认")
        api_key_output_box = gr.Textbox(label="api_key验证结果", interactive=False)
        api_key_btn.click(fn=api_key_confirm, inputs=api_key_box, outputs=[api_key_output_box])

        gr.Markdown(WEB_CONFIG.get("description_1", "请在这里输入您走迷宫的方式（将由阿里云百炼模型解析）"))
        gr.Markdown(WEB_CONFIG.get("description_2", "您的选择将填入如下文字模板：智能小车，请你从入口走到出口，请在第一个路口__，在第二个路口__，在第三个路口__"))
        with gr.Row():
            turn_options = ["Left", "Right", "Straight"]
            cross1 = gr.Radio(label="第一个岔路口", choices=turn_options, value="Straight")
            cross2 = gr.Radio(label="第二个岔路口", choices=turn_options, value="Straight")
            cross3 = gr.Radio(label="第三个岔路口", choices=turn_options, value="Straight")
        answer_btn = gr.Button("解析")
        output_box = gr.Textbox(label="解析结果", interactive=False)
        with gr.Row():
            launch_btn = gr.Button("发车", visible=False)
            stop_btn = gr.Button("停车并关机", visible=False, variant="stop")
            image = gr.Image(str(BASE_DIR / "frontend" / "car.png"), label="我们发车啦~", visible=False)
        
        stop_output = gr.Textbox(label="系统状态", visible=False)
        
        answer_btn.click(get_turns, inputs=[cross1, cross2, cross3], outputs=[output_box, launch_btn])
        launch_btn.click(launch_ros, inputs=[], outputs=[image, stop_btn])
        
        # 触发停车与关机逻辑
        stop_btn.click(stop_car_and_ros, inputs=[], outputs=[stop_output, image, stop_btn])

    try:
        demo.launch(
            server_name=WEB_CONFIG.get("server_name", "0.0.0.0"),
            server_port=int(WEB_CONFIG.get("server_port", 7860)),
            share=bool(WEB_CONFIG.get("share", False)),
        )
    finally:
        # 兜底：如果是通过终端 Ctrl+C 关停的网页端，同样触发清理停车
        if not is_shutting_down:
            print("检测到 Gradio 被外部关闭，触发清理兜底...")
            perform_cleanup()
        print("Exit.")


if __name__ == "__main__":
    main()