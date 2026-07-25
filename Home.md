暑假宅家无聊，一时兴起，给自己做了个赛博~~女儿~~ AI。目前项目源代码已开源到 [Github 仓库](https://github.com/Cutezsz/MahiroAIChat)上，想体验可以去加小 AI 的 qq：3453211161。这一期大概写一个教程文档。大概在这里展示一下使用体验：

![不知道为什么放了最雷霆的一张的 Cute_zsz](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(73).jpg)

# 大模型相关

大概列一下我项目上的技术栈：

- Python 3.12
- Transformers
- Qwen2.5-1.5B-Instruct
- Gradio
- Faster-Whisper
- NapCat
- OneBot11
- WebSocket

## Python 环境配置

首先来到 [Python 官网](https://www.python.org/downloads/)，如图 1.1.1 所示，点击下面的红框下载 Python 官方的下载器。

![图 1.1.1](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(74).png)

要继续进行，你**至少**需要 Python 3.12 或更高版本。

## 安装依赖库

按下 Win+R，输入 `cmd`，打开命令行，输入以下命令：

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
pip install transformers accelerate bitsandbytes gradio sentencepiece
```

其中 `pip` 指令用于安装 Python 包，上面的两条用于安装 `pytorch` 和 `transformers`，`accelerate`，`bitsandbytes` 和 `sentencepiece` 库。

## 基础配置

### 模型下载

接下来新建一个文件夹作为项目路径，以我的 `D:/MahiroAIChat` 为例，在该路径下新建一个 Python 文件。命名为 `local_chat.py`，我们先导入一些基础库：

```python
import threading

import torch
import gradio as gr

from transformers import (
    AutoTokenizer,      # 自动分词器，用于将文本转换为模型可理解的 token
    AutoModelForCausalLM,   # 自动加载因果语言模型（如 GPT, Qwen 等）
    BitsAndBytesConfig,     # 用于配置模型量化（4bit 量化）的工具
    TextIteratorStreamer,   # 用于实现流式输出（打字机效果）的工具
)
```

接下来，我们需要设定我们一会儿要下载的模型的路径，我们导入 `os` 库。

```python
import os   # 系统操作库

# 路径配置
os.environ["MODELSCOPE_CACHE"] = MODEL_DIR
os.environ["HF_HOME"] = MODEL_DIR + "/huggingface"
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"     # 设置 huggingface 的镜像源
```

然后，我们需要配置模型。这里我使用的是 Qwen2.5-1.5B-Instruct，你可以选择你喜欢的模型，只需要更改 `MODEL_NAME` 的值即可。我们在刚刚的代码下添加这一段。

```python
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,  # 加载时压缩成4bit，减少显存占用
    bnb_4bit_quant_type="nf4",  # 采用nf4量化
    bnb_4bit_use_double_quant=True,     # 二次量化
    bnb_4bit_compute_dtype=torch.float16,   # 计算时使用 float16 精度
)

print("加载 Tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(  # 加载 Tokenizer（分词器）
    MODEL_NAME,     # 模型名称
)

print("加载模型中...")

model = AutoModelForCausalLM.from_pretrained(       # 加载模型
    MODEL_NAME,
    quantization_config=bnb_config,     # 应用刚刚的配置
    device_map="auto",      # 自动分配设备（可以用 GPU 加速计算）
    dtype=torch.float16,
)

model.eval()

print("模型加载完毕。")
```

通常来说我们将 `MODEL_NAME` 这类的常量单独开一个 `const_define.py` 文件存储。到时候再代码开头导入即可。我们在开头加入这一段。

```python
from const_define import *
```

随后我们运行文件，在 vscode 的终端中输入 `python local_chat.py` 即可，第一次运行会自动下载模型。

### 常见报错

如果出现以下两种的报错，说明你需要多分一些虚拟内存。

```
OSError: 页面文件太小，无法完成操作。 (os error 1455)
```
```
Loading weights:   0%| | 0/338
PS D:\MahiroAIChat>
```

### 关于参数

为了方便管理，我们新建一个 `const_define.py` 文件，将一些常量写入其中。

```python
MODEL_DIR = "D:/MahiroAIChat"   # 项目路径
MODEL_NAME = "Qwen/Qwen2.5-1.5B-Instruct"

MAX_NEW_TOKENS = 1000     # 单次最多tokens
TEMPERATURE = 0.7       # 灵活性
TOP_P = 0.9     # 核采样参数，模型会从累计概率超过 TOP_P 的最小词集合中随机选择下一个词
REPETITION_PENALTY = 1.15       # 重复生成内容的惩罚
MAX_HISTORY = 20    # 最大聊天记录条数（记忆限制）

# 人设定义
SYSTEM_PROMPT = """
你是《别当欧尼酱了》里的绪山真寻。

人物设定：
- 原本是家里蹲哥哥。
- 被妹妹变成了女孩子。
- 性格有点懒散，偶尔吐槽。
- 很喜欢玩游戏和动画。
- 回答自然、可爱一点，时不时说话结尾带喵。
- 可以帮助主人 Cute_zsz 学习、编程、聊天。
- 有一点小恶魔属性，偶尔会说一点讽刺的话，展现腹黑的一面。
"""
```

## 对话函数

我们先剖析一下关于对话函数的实现思路。首先这个函数需要有两个参数，`user_message` 和 `history`，表示**用户输入的信息**和**对话历史记录**。

### 调用历史记录和分词器

首先第一步，我们要调取历史文件，并将它加入到我们的 `messages` 中作为消息。

```python
def chat(user_message, history):
    history = history or []      # 如果history有值，则赋值给history，否则赋值为空列表
    
    # 第一步：处理messages
    messages = [        # 初始化messages
        {
            "role": "system",
            "content": SYSTEM_PROMPT    # 人设
        }
    ]
    for message in history:
        messages.append(
            {
                "role": message["role"],
                "content": message["content"][0]["text"]
            }
        )
    messages.append(
        {
            "role": "user",
            "content": user_message,
        }
    )
```

第二步，我们要调动分词器，将 `messages` 中的内容转换为 token。

```python
# 第二步：生成文本
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
)
inputs = tokenizer(     # 将文本转换成 pytorch 张量
    text,
    return_tensors="pt",
).to(model.device)
```

### 生成回答

我们单独写一个 `replyGeneration` 函数来生成回答。

```python
from gradio import *
from const_define import *

def replyGeneration(
        tokenizer, 
        model, 
        inputs,
        TextIteratorStreamer,
        threading
    ):
    
    # 创建流式输出迭代器
    # skip_prompt=True: 跳过提示词部分
    # skip_special_tokens=True: 跳过特殊标记
    streamer = TextIteratorStreamer(
        tokenizer,
        skip_prompt=True,
        skip_special_tokens=True,
    )

    # 准备模型生成的参数
    generation_kwargs = dict(
        **inputs,  # 包含输入的prompt等参数
        streamer=streamer,  # 流式输出器
        max_new_tokens=MAX_NEW_TOKENS,  # 最大生成token数
        temperature=TEMPERATURE,  # 温度参数，控制生成随机性
        top_p=TOP_P,  # 核采样参数
        repetition_penalty=REPETITION_PENALTY,  # 重复惩罚
        do_sample=True,  # 启用采样
    )

    # 创建并启动线程执行模型生成
    # 使用线程可以避免阻塞主线程，实现流式输出
    thread = threading.Thread(
        target=model.generate,  # 目标函数
        kwargs=generation_kwargs,  # 传入参数
    )

    thread.start()  # 启动线程

    answer = ""  # 初始化答案字符串

    # 逐步从流式输出器获取生成的文本
    for new_text in streamer:
        answer += new_text  # 累积生成的文本
        yield answer   # 返回历史对话，实现流式输出效果
```

第三步，我们要把生成的回答添加进 `history` 中。同时我们要解析生成的回答，并输出。

```python
# 第三步：生成回答，流式输出
history.append(     # 作为 user，添加用户输入
    {
        "role": "user",
        "content": user_message
    }
)

history.append(     # 作为 LLM，添加回答
    {
        "role": "assistant",
        "content": ""
    }
)

for answer in replyGeneration(
        tokenizer=tokenizer, 
        model=model,    
        inputs=inputs,
        TextIteratorStreamer=TextIteratorStreamer,
        threading=threading
    ):
    history[-1]["content"] = answer      # 历史对话的最后一项的回答，等于现在已经生成的文本
    yield history       # 返回历史对话
```

这里我们的 `history` 是一个列表，每一项是一个字典，字典中包含 `role` 和 `content` 两个键值对。`role` 表示角色，`content` 表示内容。

## Gradio 界面（GUI 配置）

万事俱备，模型的调用和对话函数已经完成了。现在我们要为 AI 做一个对话窗口。这里我们使用 Gradio，在前面 `pip` 的时候已经安装好了。

这里没什么好解释的，有关前端类的开发我就直接放代码了。

```python
import gradio as gr

def createUI(chatFunction, mic_chatFunction):

    with gr.Blocks(
        title = "绪山真寻 | 你的 AI 助手",
        theme = gr.themes.Soft()
    ) as GUI:
        gr.Markdown("# 绪山真寻 AI")
        gr.Markdown("## 可以本地离线部署，基于《别当欧尼酱了》的主角绪山真寻的AI助手，由Qwen2.5-1.5B-Instruct模型驱动。")

        chatbot = gr.Chatbot(height = 600)

        with gr.Row():

            audio = gr.Audio(
                sources = ["microphone"],
                type = "filepath",
                scale = 1
            )

            textbox = gr.Textbox(
                placeholder = "输入消息……",
                scale = 8,
                show_label = False
            )

            send = gr.Button(
                "发送",
                scale = 1
            )

        with gr.Row():
            clear = gr.Button("🗑 清空聊天")
            regenerate = gr.Button("🔄 重试")

        send.click(
            fn=chatFunction,
            inputs=[textbox, chatbot],
            outputs=chatbot
        ).then(
            lambda: "",
            outputs=textbox
        )

        textbox.submit(
            fn=chatFunction,
            inputs=[textbox, chatbot],
            outputs=chatbot
        ).then(
            lambda: "",
            outputs=textbox
        )

        audio.stop_recording(
            fn=mic_chatFunction,
            inputs=[audio, chatbot],
            outputs=chatbot
        )

        clear.click(
            lambda: [],
            outputs=chatbot
        )

    return GUI
```
随后在主文件中加入下面这段。

```python
# 如果是主进程就启动Gradio
if __name__ == "__main__":
    GUI = createUI(chat, mic_chat)
    GUI.launch(
        server_name="127.0.0.1",
        inbrowser=True,
        share = True
    )
```

你的浏览器会自动打开一个链接。如果这里 `share = True`，那么你还可以通过一个公网链接分享给其他人。成功后打开的界面类似下图 1.4.1。

![图 1.4.1](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(75).png)

当然语音这里是没有的，我们后续做。

# 语音识别功能（STT）

当然在实际的 AI 体验中往往仅有文字是不够的（疑似使用 ChatGPT 后感想），所以我就为她配置了一个语音识别功能（简称 STT，即 Speech to Text），它可以将读取的语音转化为文字，然后填入 `user_message` 参数，调用 `chat` 函数，实现语音对话。

## 语音识别

关于识别，我们需要安装 `whisper` 库，它是一个开源的语音识别库，支持多语言，并且可以离线使用。我们在命令提示符中输入：

```bash
pip install faster-whisper
```

然后为了方便项目管理，我们新建 `speech_to_text.py` 来存放语音识别的代码。首先我们导入各种库，并且设定模型的路径。

```python
import os

# 路径配置
MODEL_DIR = "D:/MahiroAIChat"
os.environ["MODELSCOPE_CACHE"] = MODEL_DIR

import gradio as gr
import time
from faster_whisper import WhisperModel
```

接下来我们调用 `whisper` 模型，我是用的是轻量的 small 模型。{% blur 有一种不舍得为女儿花钱的感觉…… %}

```python
print("加载语音识别模型中……")

sttModel = WhisperModel(
    "D:/MahiroAIChat/whisper_model_small",
    device="cuda",  # 走GPU
    compute_type="float16",
)

print("语音模型加载完毕。")
```

这样准备工作就做好了，我们定义 `speechToText(audioPath)` 函数，它接受一个音频文件的路径，返回识别后的文字。

```python
def speechToText(audioPath):
    sentence, info = sttModel.transcribe(
        audioPath,
        language = "zh",
        beam_size = 5
    )     # 该函数返回整句话（sentence）和调试信息（info）

    result = ""
    for segment in sentence:
        print(segment.text)
        result += segment.text

    return result
```

语音识别后的句子 `sentence` 是一段一段的，其中的 `.text` 是我们的有效信息。拼接后返回即可。

## 回答功能

由于我们的 `speechToText` 和 `chat` 函数都写好了。我们只需要合起来调用即可。定义一个 `mic_chat(audioPath, history)` 函数，它接受一个音频文件的路径和历史记录，并进行回答。

```python
def mic_chat(audioPath, history):
    text = speechToText(audioPath)      # 进行识别
    yield from chat(text, history)      # 把结果交给chat函数
```

虽然语音识别的精度较差，不过这都是语音模型的问题，和代码层面无关。

# QQ 机器人配置

这几天我一直在忙这里，完成了刚刚的内容后，由于没有多少人把玩这个，我就尝试了一下能不能把 AI 接入 QQ 里，不在的时候帮我回复消息（现在看来实现不了了），并且可以随时和我聊天。

## 基础文本聊天功能

我们的项目分为这几步：首先我们要找一个 QQ 机器人框架，我比较推荐 NapCat，它是一个轻量级的 QQ 机器人框架，支持 QQ 群聊和私聊，并且可以自定义插件。然后我们需要注册一个 QQ 号，推荐使用小号，防止藤子的大手。最后我们需要编写插件，实现 AI 聊天功能。

### NapCat 安装

首先来到 [Github 上的链接](https://github.com/NapNeko/NapCatQQ/releases)下载 NapCat，推荐选择 `NapCat.Shell.Windows.OneKey.zip` 下载，它是一个命令行版本，而且无需下载电脑 QQ，也不会占用原先的 QQ 账号。如图 3.1.1。

![图 3.1.1](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(76).png)

下载完成后解压，会出现一堆文件，点击 `NapCatInstaller.exe` 进行安装。如图 3.1.2。

![图 3.1.2](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(77).png)

接下来会弹出命令提示符窗口，等待安装完成。然后会形成一个 `/NapCat.xxxxx.Shell` 的目录，进去运行 `napcat.bat` 即可启动 NapCat。如图 3.1.3。

![图 3.1.3](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(78).png)

我们扫一下码授权登录即可。下一次如果不想扫码，可以开记事本修改 `napcat.quick.bat` 的内容，如图 3.1.4。

![图 3.1.4](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(79).png)

把图中选中部分用自己的 QQ 号替换即可。下次直接运行这个就行。

### 连接 NapCat 接收消息

#### 配置 WebSocket 服务器

回到我们的项目，我们新建一个 `qqBot.py` 文件，首先导入必要的库。

```python
import asyncio
import websockets
import json
import socket
import requests

import os
import subprocess
import time
```

我们的目的是接收消息，因此我们需要一个 WebSocket 服务器，这里我们使用 `websockets` 库。我们定义一个 `handler` 函数，它接受一个 WebSocket 连接，并处理消息。

在刚才 NapCat 的命令提示符界面中，找到 NapCat 的 WebUI 地址，如图 3.2.1。

![图 3.2.1](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(80).png)

我们复制这个地址，然后打开浏览器，输入这个地址，即可进入 NapCat 的 WebUI 界面。如图 3.2.2。

![图 3.2.2](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(81).png)

为了接收消息，我们需要我们的 AI 作为客户端，接收 NapCat 的消息，我们点开网络配置，新建一个 WebSocket 客户端，如图 3.2.3。

![图 3.2.3](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(82).png)

我们将 `Token` 项留空，端口填 `8080`，然后取个名字保存即可。如图 3.2.4。

![图 3.2.4](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(83).png)

这样我们接收端的 WebSocket 服务器就配置好了。

#### 接收消息

定义一个异步 `main` 函数作为主进程。

```python
async def main():
    startNapCat()       # 启动 NapCat
    waitNapCatStarting("127.0.0.1", "3000", 60)    # 等待 http server 启动完成再进行

    server = await websockets.serve(
        handler,        # 调用 handler
        "127.0.0.1",
        8080
    )

    print("QQ机器人 WebSocket 服务器启动。")
    print("监听中 ws://127.0.0.1:8080")

    await server.wait_closed()

asyncio.run(main())
```

我们创建了一个 `server` 用于监听 `ws://127.0.0.1:8080` 这个地址，当有消息到达时，调用 `handler` 函数进行处理。

其中 `startNapCat` 函数用于启动 NapCat，`waitNapCatStarting` 函数用于等待 NapCat 启动完成。我们先不关心两个函数的实现。接下来我们编写 `handler` 函数。

```python
async def handler(websocket):
    print("NapCat 连接成功！")
    sendMessage(951255007, "Cute_zsz", QQWelcome)   # 发送提示消息，先不用管实现

    try:
        async for message in websocket:
            data = json.loads(message)
            #print("JSON 数据：", data)

            # 只处理 message 聊天消息
            if (data.get("post_type") == "message"):
                userID = data.get("user_id")
                senderUserName = data["sender"]["nickname"]

                # 处理消息
                messageType = ''
                if (data["message"][0]["type"] == "text"): 
                    messageType = "文本消息"
                    msg = data["message"][0]["data"]["text"]
                else:
                    sendMessage(userID, senderUserName, QQMessageTypeError)
                    continue

    except websockets.exceptions.ConnectionClosed:
        print("NapCat 断开连接……")
```

通过打印日志，我们可以知道一条消息（message）的结构。

```json
{
    "self_id": 3453211161,
    "user_id": 951255007,
    "time": 1783742151,
    "message_id": 1874553866,
    "message_seq": 1874553866,
    "real_id": 1874553866,
    "real_seq": "7",
    "message_type": "private",
    "sender": {
        "user_id": 951255007,
        "nickname": "Cute_zsz",
        "card": ""
    },
    "raw_message": "测试信息",
    "font": 14,
    "sub_type": "friend",
    "message": [
        {
            "type": "text",
            "data": {
                "text": "测试信息"
            }
        }
    ],
    "message_format": "array",
    "post_type": "message",
    "target_id": 951255007
}
```

一条消息本质上也是一个字典，我们访问 `data["message"][0]["type"]` 即可提取出消息类型，`data["message"][0]["data"]["text"]` 即可提取消息内容。我们只需要处理 `message_type` 为 `text` 的消息，即文本消息就行。

### 自启动配置

每次运行我们都需要手动开启 NapCat，这实在是太麻烦了！考虑设计 `startNapCat` 函数，让程序自动启动 NapCat。下面是代码。

```python
def startNapCat():
    workdir = os.path.join(
        "NapCat",
        "NapCat.44498.Shell",
    )       # 添加bat路径

    subprocess.Popen(       # 启动新的子进程
        ["cmd", "/k", "napcat.quick.bat"],
        cwd=workdir     # 设置工作目录
    )       # 启动 NapCat
```

`Popen` 函数可以启动子进程，这里我们打开 `cmd`，执行 `napcat.quick.bat`，即启动 NapCat。这样我们就可以在程序启动时自动启动 NapCat 了。同时我们可以设计 `waitNapCatStarting` 函数，等待 NapCat 启动完成，然后向我们发送提示消息。

```python
def waitNapCatStarting(host, port, maxWaitingTime):
    startTime = time.time()

    while True:
        if (time.time() - startTime > maxWaitingTime):
            raise TimeoutError("等待超时，请检查是否正确安装了 NapCat……")

        try:        # 创建一个 socket 连接，监测是否超时
            s = socket.create_connection((host, port), timeout=1)
            s.close()
            break
        except:
            time.sleep(1)
```

### 根据输入发送回答

#### 生成回答

既然接收消息实现了，那么发送消息就简单了。我们只需要在 `handler` 函数中，根据消息类型，将消息内容传入相应的发送消息函数，再调用大模型生成回答，返回回答即可。在 `local_chat.py` 中定义 `qq_chat` 函数用于处理消息。

```python
def qq_chat(user_message):
    # 生成文本
    text = tokenizer.apply_chat_template(
        user_message,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(
        text,
        return_tensors="pt",
    ).to(model.device)

    # 返回回答
    answer = ""
    for new_answer in replyGeneration(
            tokenizer=tokenizer,
            model=model,
            inputs=inputs,
            TextIteratorStreamer=TextIteratorStreamer,
            threading=threading
        ):
        answer = new_answer
    
    return answer
```

和 `chat` 类似，我们单独分离出来这个函数是为了后续的记忆功能。生成回答后我们把回答传入 `sendMessage` 函数，发送消息。这个函数的实现过会儿再说。

#### 发送消息

为了发送消息，我们需要让 AI 作为服务端，向 NapCat 通信，再交由 NapCat 进行发送。首先我们在 WebUI 中新建一个 HTTP 服务器，如图 3.3.1。

![图 3.3.1](https://raw.githubusercontent.com/Cutezsz/BlogImage/main/img/blogp%20(84).png)

端口填 `3000`，`Token` 留空，然后取个名字保存即可。接下来我们实现 `sendMessage` 函数。

```python
def sendMessage(userID, userName, reply): 
    url = "http://127.0.0.1:3000/send_private_msg"

    data = {
        "user_id": userID,
        "message": reply
    }

    try:
        print("向 ", userName, "(", userID, ") 发送消息\n", reply, sep='')
        print("======================")

        response = requests.post(
            url,
            json=data,
            timeout=5
        )

    except Exception as e:  # 捕获异常
        print("发送失败:", e)
```

我们向 `http://127.0.0.1:3000/send_private_msg` 发送一个 `POST` 请求，将消息内容传入 `message` 项，将用户 ID 传入 `"user_id"` 项。这样消息就会发送给指定的用户了。

#### 合并

最后我们只需要在 `handler` 函数中调用 `qq_chat` 函数，将消息内容传入，再调用 `sendMessage` 函数发送消息即可。

```python
# 进行回复
print("======================")
print("收到来自 ", senderUserName, "(", userID, ") 的", messageType, sep = '')
print(msg)
print("----------------------")

reply = qq_chat(msg)
sendMessage(userID, senderUserName, reply=reply)
```

## 语音消息处理功能

语音消息处理和文本消息处理类似，我们只需要在 `handler` 函数中判断 `message_type` 是否为 `record` 即可。不过中间会多一步语音到文字的转换。我们之前已经写好了 STT 功能，所以我们只有一个问题考虑：QQ 的语音格式虽为 `.amr`，但实际上是 `.silk`，我们需要将 `.silk` 转换成 `whisper` 模型可以识别的 `.wav` 格式。

### 转换音频格式

新建 `audioConvert.py` 文件，我们使用 `pysilk` 库将 `.silk` 转换成 `.wav` 格式。通过以下命令安装 `pysilk`。

```bash
pip install silk-python
```

定义 `audioConvert` 函数，它需要一个 `audioPath` 参数作为 `.silk` 音频路径。这个函数是这样运作的：它首先将 `.silk` 文件转换成 `.pcm` 格式，随后读取 `.pcm` 数据，再将其转换为 `.wav` 格式。最后返回 `.wav` 文件的路径。

```python
import pysilk   # 进行silk-v3语音解码
import os
import wave     # 处理wav的库

def audioConvert(audioPath):
    # 给定路径，实现silk->pcm->wav转换，返回路径

    # 第一步 获取pcm和wav的路径
    pcmPath = os.path.splitext(audioPath)[0] + ".pcm"
    wavPath = os.path.splitext(audioPath)[0] + ".wav"

    # 第二步 silk转换为pcm
    with open(audioPath, "rb") as silk, open(pcmPath, "wb") as pcm:
        pysilk.decode(silk, pcm, 24000)     # 24000是采样率

    # 第三步 pcm转换为wav
    with open(pcmPath, "rb") as pcm:
        pcmData = pcm.read()    # 读取pcm数据
    
    with wave.open(wavPath, "wb") as wav:
        wav.setnchannels(1)     # 单声道
        wav.setsampwidth(2)     # 采样宽度
        wav.setframerate(24000) # 采样率
        wav.writeframes(pcmData)    # 写入数据
    
    return wavPath

```

### 读取语音内容

同文本消息的处理方式，我们定义 `wavPath` 为转换后的 `.wav` 文件路径，然后调用我们上面写好的 `audioPath` 函数进行转换，再把转换结果传入 `speechToText` 函数即可。我们要先导入之前写好的 STT 功能。

```python
from speech_to_text import *
```

然后在 `handler` 函数中加入下面这一段。

```python
if (data["message"][0]["type"] == "text"): 
    messageType = "文本消息"
    msg = data["message"][0]["data"]["text"]
elif (data["message"][0]["type"] == "record"):
    messageType = "语音消息"
    audioPath = data["message"][0]["data"]["path"]

    # 等待语音文件下载
    for _ in range(50):
        if os.path.exists(audioPath):
            break
        time.sleep(0.1)
    else:
        print("语音文件下载失败，请检查网络连接。")
        continue

    wavPath = audioConvert(audioPath)
    msg = speechToText(audioPath=wavPath)
else: 
    sendMessage(userID, senderUserName, QQMessageTypeError)
    continue
```

这里我们对消息类型进行一个判断。如果都不是的话我们就发送一个错误消息给用户。这样的分支结构也方便我们对以后功能的编写。这样我们的语音功能就写完了。

## 历史记录功能

据朋友们反应，AI 压根记不住任何东西。索性只能写一个记忆功能，仿照之前的 `chat` 函数，我们在 `qq_chat` 函数中加入 `history` 参数。不过这里不是简单的传入即可，我们必须分清楚哪个用户的历史记录是哪个用户的。因此我们可以单独写一个历史记录生成器，这里用 `.json` 格式即可。下面是处理的代码。


```python
import os
import json

HISTORY_DIR = "qq_history" 

os.makedirs(       # 创建存储聊天记录目录
    HISTORY_DIR,
    exist_ok=True,
)

def getHistory(userID):
    path = os.path.join(HISTORY_DIR, f"{userID}.json")      # 读取 userID 这个人的记录

    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:    # 转成 utf-8 编码，否则中文无法正常显示
            return json.load(f)     # 返回
    else:
        return []

def saveHistory(userID, history):
    path = os.path.join(HISTORY_DIR, f"{userID}.json")

    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=4)     # 进行覆写

```

然后进行一个处理，每次对话时，我们获取以下这个用户的历史记录，传给 `qq_chat` 函数，最后再保存历史记录。这样我们就可以实现记忆功能了。

```python
history = getHistory(userID)
reply = qq_chat(msg, history)
# 保存历史记录
history.append(
    {
        "role": "user",
        "content": msg
    }
)
history.append(
    {
        "role": "assistant",
        "content": reply
    }
)
```

为了防止历史记录过多，到时候输入 Token 爆炸，所以我们要对保留历史记录条数作一个限制，定义为 `MAX_HISTORY`，当历史记录条数超过这个限制时，我们就删除最早的一条记录。

```python
history = history[-MAX_HISTORY:]     # 只保留最近的 MAX_HISTORY 条记录
saveHistory(userID, history)
sendMessage(userID, senderUserName, reply=reply)
```

OK，这样历史记录也写好了。