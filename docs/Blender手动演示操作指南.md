# PLLM Blender 手动演示指南

## 1. 准备终端

在 PLLM 仓库根目录打开 GNOME Terminal。后续需要保持运行的组件分别放在不同标签页；新标签页通常会继承当前工作目录，如果没有，请先回到仓库根目录。

可先确认当前目录正确：

```bash
test -x scripts/run_blender_demo.sh && echo "PLLM repository ready"
```

如需使用非默认配置，只需在每个终端启动命令前设置 `PLLM_CONFIG`。其他位置均由脚本读取，不要在手册命令中重复填写。

## 2. 启动 vLLM

终端 1：

```bash
bash scripts/run_blender_demo.sh vllm
```

脚本会自动启用 EER、HiberCache、睡眠模式、完整 SSD 会话状态和适合 Blender 演示的单请求参数。默认使用 SSD 冷恢复：休眠时不保留 KV pinned-host 热副本，唤醒时校验 SSD 事务并映射回原 CUDA 地址。无需手工补充 vLLM 参数。

等待日志出现 `Application startup complete` 后保持终端运行。

## 3. 启动 PLLM daemon

终端 2：

```bash
bash scripts/run_blender_demo.sh daemon
```

保持终端运行。

## 4. 启动桌面状态窗口

终端 3：

```bash
bash scripts/run_blender_demo.sh desktop
```

桌面会出现 PLLM 状态窗口。若窗口被遮挡，按 `Alt+Tab` 选择 PLLM。

## 5. 打开控制中心和 Chat

终端 4：

```bash
bash scripts/run_blender_demo.sh web
```

脚本会使用配置中的 API 地址打开控制中心和 Chat，不需要手工输入 URL。页面应显示本地模型在线。

可随时检查 daemon 和 vLLM：

```bash
bash scripts/run_blender_demo.sh status
```

## 6. 打开 Blender

终端 5：

```bash
bash scripts/run_blender_demo.sh blender
```

脚本会从 `PATH` 查找 Blender，从当前用户的演示目录查找场景，并加载仓库内的渲染配置。只会打开一个 Blender 窗口。

如果场景或 Blender 安装在自定义位置，可在执行前设置：

```bash
export PLLM_BLENDER_FILE="$(zenity --file-selection --file-filter='Blender scenes | *.blend')"
bash scripts/run_blender_demo.sh blender
```

未加入 `PATH` 的 Blender 可通过 `PLLM_BLENDER_BIN` 指定；演示入口不会猜测不明确的可执行文件。

## 7. 可选的终端监控

终端 6：

```bash
bash scripts/run_blender_demo.sh monitor
```

它会持续显示 PLLM 状态和每个 GPU 进程的显存。按 `Ctrl+C` 停止监控。

## 8. 发起持续对话

在 Chat 页面：

1. 点击“新对话”。
2. 将最大输出设置为足够覆盖一次渲染周期的长度。
3. 输入要求持续输出、展示思考过程并说明 KV/Mamba SSD offload 的问题。
4. 点击发送。
5. 确认思考过程和正文已经持续输出，再切换到 Blender。

## 9. 开始渲染

在 Blender 中按 `F12`。

演示配置会自动执行以下流程：

1. 请求 PLLM 深度休眠。
2. 将完整 KV/Mamba 与会话账本事务化写入 SSD。
3. 丢弃 KV 的 host 热副本，为 Blender 预留足够显存并开始 Cycles GPU 渲染。
4. Chat 显示微暂停和恢复状态。
5. 渲染完成后释放 Blender 显存并唤醒 vLLM。
6. 同一条原始请求继续输出，不创建第二个模型请求。

恢复状态中的 `restore_source` 应为 `ssd_cold_to_pinned_staging_then_cumem`。`ssd_read_seconds` 是校验并读入临时 pinned staging 的时间，`cumem_map_and_h2d_seconds` 是原地址映射与 H2D 时间；两者之和为物理 KV 恢复时间。临时 staging 在 H2D 完成后立即释放，不是休眠期间保留的热副本。

## 10. 会话管理演示

在 Chat 左侧依次测试：

1. 新建对话。
2. 打开旧对话。
3. 再次打开刚创建的对话。
4. 保留这些历史对话，以便演示结束后重新打开和对比。

垃圾桶执行永久删除，只应用于明确创建的临时测试会话；正常演示不需要删除任何历史。

## 11. 手动休眠与恢复

不启动 Blender 时也可以通过统一入口测试：

```bash
bash scripts/run_blender_demo.sh hibernate
bash scripts/run_blender_demo.sh wake
```

## 12. 停止演示

1. 如果 Blender 正在渲染，先按 `Esc`，等待显存释放和 Chat 恢复。
2. 关闭 Blender。
3. 在 monitor、desktop、daemon 和 vLLM 终端依次按 `Ctrl+C`。

不要在渲染过程中强制杀死 Blender，也不要在恢复过程中连续重复发送唤醒请求。
