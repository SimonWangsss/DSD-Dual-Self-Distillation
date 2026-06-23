
import torch, argparse, os
from src.training.lightningmodule.joint_at_ss import JointATSSLightning

def save_state(module, out_path):
    # 兼容 S5._load_ckpt：它会先 torch.load(path)，若含 state_dict 字段则取其
    sd = module.state_dict()
    torch.save({'state_dict': sd}, out_path)
    print(f"Saved: {out_path} ({len(sd)} params)")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--joint_ckpt', required=True, help='JointATSSLightning ckpt 路径')
    ap.add_argument('--lightning_args_yaml', required=True,
                    help='用于构造 lightning_module 的 at_ss.yaml (读取 lightning_module.args)')
    ap.add_argument('--out_dir', required=True)
    ap.add_argument('--tag_name', default='tagger_split.ckpt')
    ap.add_argument('--sep_name', default='separator_split.ckpt')
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # 读取 lightning_module args
    import yaml
    with open(args.lightning_args_yaml) as f:
        y = yaml.safe_load(f)
    lm_args = y['lightning_module']['args']

    # 载入 joint lightning
    plm = JointATSSLightning.load_from_checkpoint(
        args.joint_ckpt,
        strict=False,
        **lm_args
    )
    model = plm.model.eval()

    tagger = model.tagger
    separator = model.separator

    save_state(tagger, os.path.join(args.out_dir, args.tag_name))
    save_state(separator, os.path.join(args.out_dir, args.sep_name))

if __name__ == '__main__':
    main()