"""
Renders one episode (trained checkpoint vs heuristic bot) to an MP4 so it can
be watched without a live display. Reuses eval.harness.play_episode's exact
inference path (frame stacking, agent indicator, deterministic policy) but
captures env.render(mode="rgb_array") each step instead of opening a window.

Encodes with libx264 (via the imageio-ffmpeg bundled binary) rather than
cv2.VideoWriter's default mp4v/MPEG-4-part-2 codec -- browsers (Chrome,
Safari, the Artifacts viewer) generally can't decode mp4v-in-mp4 for
<video>, so a cv2-written file looks broken even though it's valid MP4.
"""
import argparse
import subprocess

import imageio_ffmpeg
import numpy as np
import torch

from config.env_config import RunConfig, assert_wrapper_spec_confirmed
from envs.factory import make_raw_env
from envs.preprocessing import FrameStacker, append_agent_indicator
from eval.benchmarks import BENCHMARKS, get_ram
from training.ppo import build_model


@torch.no_grad()
def render_episode(ckpt_path, cfg, device, out_path, opponent_name="heuristic",
                    spawn_agent_name="first_0", scale=4, fps=30, max_frames=None):
    model = build_model(cfg).to(device)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(payload.get("policy_state_dict", payload))
    model.eval()

    opponent = BENCHMARKS[opponent_name](seed=0)

    env = make_raw_env(dict(cfg.env_kwargs, render_mode="rgb_array"))
    env.reset()
    opponent.reset()

    frame_stack_n = 4
    stacker = FrameStacker(num_stack=frame_stack_n, size=cfg.obs_shape[1:])
    other_name = "second_0" if spawn_agent_name == "first_0" else "first_0"
    agent_idx = 0 if spawn_agent_name == "first_0" else 1
    use_indicator = cfg.wrapper_spec.get("agent_indicator", False)
    first_frame_seen = False

    ffmpeg_proc = None
    n_frames = 0

    for agent in env.agent_iter():
        obs, reward, term, trunc, info = env.last()

        frame = env.render()
        if frame is not None:
            frame_rgb = np.asarray(frame)
            h, w = frame_rgb.shape[:2]
            if scale != 1:
                frame_rgb = np.kron(frame_rgb, np.ones((scale, scale, 1), dtype=frame_rgb.dtype))
            if ffmpeg_proc is None:
                out_h, out_w = frame_rgb.shape[:2]
                ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
                cmd = [
                    ffmpeg_exe, "-y", "-loglevel", "error",
                    "-f", "rawvideo", "-pix_fmt", "rgb24",
                    "-s", f"{out_w}x{out_h}", "-r", str(fps), "-i", "-",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                    out_path,
                ]
                ffmpeg_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            ffmpeg_proc.stdin.write(np.ascontiguousarray(frame_rgb).tobytes())
            n_frames += 1
            if max_frames and n_frames >= max_frames:
                break

        if term or trunc:
            action = None
        elif agent == spawn_agent_name:
            stacked = stacker.reset(obs) if not first_frame_seen else stacker.push(obs)
            first_frame_seen = True
            if use_indicator:
                stacked = append_agent_indicator(stacked, agent_idx)
            obs_t = torch.from_numpy(np.ascontiguousarray(stacked)).unsqueeze(0).to(device)
            action, _logp, _value = model.act(obs_t, deterministic=True)
            action = int(action.item())
        else:
            ram = get_ram(env)
            action = opponent.act(observation=obs, ram=ram)
        env.step(action)

    env.close()
    if ffmpeg_proc is not None:
        ffmpeg_proc.stdin.close()
        ffmpeg_proc.wait()
    return n_frames


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/latest.pt")
    ap.add_argument("--opponent", default="heuristic", choices=list(BENCHMARKS.keys()))
    ap.add_argument("--out", default="eval/session.mp4")
    ap.add_argument("--scale", type=int, default=4)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--allow-unconfirmed-wrapper", action="store_true")
    args = ap.parse_args()

    cfg = RunConfig()
    if not args.allow_unconfirmed_wrapper:
        assert_wrapper_spec_confirmed()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n = render_episode(args.ckpt, cfg, device, args.out, opponent_name=args.opponent,
                        scale=args.scale, fps=args.fps, max_frames=args.max_frames)
    print(f"Wrote {n} frames to {args.out}")


if __name__ == "__main__":
    main()
