from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from dubbing_pipeline.director_agent import enrich_dialogue_to_script, script_to_yaml
from dubbing_pipeline.mcp_server import collect_doctor_report
from dubbing_pipeline.packs import load_pack
from dubbing_pipeline.parser import load_script
from dubbing_pipeline.pipeline import run_pipeline_sync


def _load_dotenv_if_present(env_path: Path) -> None:
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _cmd_parse(args: argparse.Namespace) -> int:
    doc = load_script(args.script)
    print(f"剧本标题: {doc.title} (project_id={doc.project_id}, 镜头数={len(doc.shots)})")
    print("-" * 76)
    for s in doc.shots:
        print(
            f"[{s.shot_id}] 角色={s.character:<8} 情绪={s.emotion:<10} "
            f"画面={s.visual_mode.value:<10} 停顿={s.pause_after:.2f}s | {s.text}"
        )
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir).resolve()
    _load_dotenv_if_present(base_dir / ".env")
    characters_path = args.characters
    pack_dir_arg: Path | None = None
    voice_refs_arg: Path | None = None
    if args.pack:
        pack_dir_arg, pack_cfg = load_pack(args.pack)
        voice_refs_arg = pack_cfg.resolve_voice_refs_path(pack_dir_arg)
        characters_path = str(pack_cfg.resolve_characters_path(pack_dir_arg))
    summary = run_pipeline_sync(
        script_path=args.script,
        characters_path=characters_path,
        settings_path=args.settings,
        provider_override=args.provider,
        base_dir=base_dir,
        output_dir_override=args.output_dir,
        pack_dir=pack_dir_arg,
        voice_refs_path=voice_refs_arg,
    )
    print(f"完成项目: {summary.title} ({summary.project_id}) | Provider: {summary.provider}")
    for s in summary.shots:
        tag = "CACHE" if s.cached else "GEN  "
        print(
            f"  [{tag}] {s.shot_id} ({s.display_name}) {s.duration_sec:.2f}s "
            f"[{s.visual_mode.value}] -> {Path(s.audio_path).name}"
        )
    print("-" * 76)
    print(
        f"总镜头: {summary.total_shots} | 新生成: {summary.generated} | 缓存命中: {summary.cached} "
        f"| 音频总长: {summary.total_audio_sec:.2f}s | 待渲染Comfy镜头: {summary.pending_visual_count}"
    )
    print(f"清单已写入: {summary.manifest_path}")
    return 0


def _cmd_doctor(args: argparse.Namespace) -> int:
    report = collect_doctor_report(pack_dir=args.pack)
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"Python: {report['python']['version']} ({report['python']['executable']})")
        print(f"Tools: {report['tools']}")
        print(f"Services: {report['services']}")
        print(f"Pack: {report['pack']}")
    return 0 if report["pack"].get("valid") else 1


def _cmd_direct(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    raw = in_path.read_text(encoding="utf-8")
    doc = enrich_dialogue_to_script(
        raw,
        template=args.template,
        project_id=args.project_id,
        title=args.title or args.project_id,
    )
    yaml_text = script_to_yaml(doc)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(yaml_text, encoding="utf-8")
        print(f"已生成分镜剧本: {out_path} (template={doc.template}, shots={len(doc.shots)})")
    else:
        print(yaml_text)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dubpipe", description="二创动画配音与粗剪自动化流水线 CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_parse = sub.add_parser("parse", help="解析并校验 YAML/Markdown 剧本")
    p_parse.add_argument("script", help="剧本文件路径 (.yaml / .md)")
    p_parse.set_defaults(func=_cmd_parse)

    p_run = sub.add_parser("run", help="执行配音与缓存流水线")
    p_run.add_argument("script", help="剧本文件路径 (.yaml / .md)")
    p_run.add_argument(
        "--provider",
        choices=["gpt_sovits", "edge_tts", "fish_audio"],
        default=None,
        help="覆盖默认 TTS Provider",
    )
    p_run.add_argument("--pack", default=None, help="可插拔素材包目录（如 packs/demo_sample）")
    p_run.add_argument("--characters", default="configs/characters.yaml", help="角色配置文件路径")
    p_run.add_argument("--settings", default="configs/settings.yaml", help="全局配置文件路径")
    p_run.add_argument("--base-dir", default=".", help="项目根目录")
    p_run.add_argument("--output-dir", default=None, help="覆盖输出目录")
    p_run.set_defaults(func=_cmd_run)

    p_doc = sub.add_parser("doctor", help="输出运行环境与素材包体检报告")
    p_doc.add_argument("--pack", default="packs/demo_sample", help="待检测素材包目录")
    p_doc.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    p_dir = sub.add_parser("direct", help="分镜导演：纯文本对话自动加注 Director DSL 生成 YAML")
    p_dir.add_argument("input", help="纯文本对话文件路径（格式：角色: 台词）")
    p_dir.add_argument("--out", default=None, help="输出 YAML 路径（省略则打印到标准输出）")
    p_dir.add_argument("--template", default="split_stage_9x16", help="split_stage_9x16 或 galgame_16x9")
    p_dir.add_argument("--project-id", default="directed_ep", help="项目 ID")
    p_dir.add_argument("--title", default=None, help="剧本标题")
    p_dir.set_defaults(func=_cmd_direct)
    return parser


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
