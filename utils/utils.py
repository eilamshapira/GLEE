import argparse
from collections import defaultdict
import json
from copy import deepcopy
from consts import *
import string
import random
import pandas as pd
import subprocess
import shutil
from datetime import datetime


def create_prompts_from_templates(template, info):
    new_prompt = deepcopy(template)
    for key in info:
        new_prompt = new_prompt.replace(key, f"{info[key]}")
    return new_prompt


def read_as_defaultdict(path, default_value=None):
    """
    Reads a json file as a default dict
    """
    with open(path, 'r') as f:
        data = json.load(f)

    def_dic = defaultdict(lambda: default_value)
    for key in data:
        def_dic[key] = data[key]
    return def_dic


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', 'y', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', 'n', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


def pretty_number(x):
    x = f"{x:,.2f}"
    x = x.rstrip('0').rstrip('.')
    return x


class DataLogger:
    def __init__(self, player_1, player_2, **args):
        self.player_1 = player_1
        self.player_2 = player_2
        self.actions = []
        self.game_id = ''.join(random.choices(string.ascii_uppercase + string.digits, k=16))
        self.args = args
        self.partial_save_enabled = True  # Enable partial saves by default
        self._partial_save_counter = 0
        self._output_path = None

    def _get_output_path(self):
        """Get the output path, creating it if needed."""
        if self._output_path is None:
            sub_folders = "/".join(self.game_id[:3])
            exp_name_path = self.args.get('experiment_name', 'default')
            self._output_path = f"{OUTPUT_DIR}/{exp_name_path}/{self.args['game_type']}/{sub_folders}/{self.game_id}"
        return self._output_path

    def _build_config(self, partial=False):
        """Config to persist. Injects each player's ACTUAL model_name so human
        games record the real opponent instead of only the 'otree_LLM' type
        placeholder (gemini-1.5-flash was merely a runtime default)."""
        config = dict(self.args)
        config['date'] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        config['commit'] = get_commit_hash()
        if partial:
            config['partial'] = True
        for pid, player in [(1, self.player_1), (2, self.player_2)]:
            model = getattr(player, 'model_name', None)
            if not model:
                continue
            config[f'player_{pid}_model'] = model
            player_args = config.get(f'player_{pid}_args')
            if isinstance(player_args, dict):
                player_args = dict(player_args)
                player_args['model_name'] = model
                config[f'player_{pid}_args'] = player_args
        return config

    @staticmethod
    def _player_log_df(player):
        """Conversation log for one player. Adds a 'reasoning' column when the
        model returned reasoning traces, so the full conversation (including
        thinking) is saved for later training."""
        df = pd.DataFrame(player.history, columns=['prompt', 'response'])
        reasoning = getattr(player, 'reasoning_history', None)
        if reasoning and len(reasoning) == len(df) and any(r is not None for r in reasoning):
            df['reasoning'] = reasoning
        return df

    @staticmethod
    def _write_raw_calls(player, path):
        """Full-fidelity provider log: one JSON line per completion attempt
        (incl. format-failures and errors) with the raw response object, usage /
        reasoning-token counts, reasoning trace and litellm-computed cost. This
        is everything the provider returned — kept for follow-up research."""
        records = getattr(player, 'call_records', None)
        if not records:
            return
        with open(path, 'w') as f:
            for rec in records:
                f.write(json.dumps(rec, default=str) + "\n")

    def add_action(self, **kwargs):
        player_name, data, round_number = kwargs['player_name'], kwargs['data'], kwargs['round_number']
        data["player"] = player_name
        data["round"] = round_number
        self.actions.append(data)

        # Auto-save partial logs every 5 actions
        self._partial_save_counter += 1
        if self.partial_save_enabled and self._partial_save_counter % 5 == 0:
            self._save_partial_logs()

    def _save_partial_logs(self):
        """Save player logs even if game hasn't completed."""
        try:
            output_path = self._get_output_path()
            partial_dir = os.path.join(output_path, ".partial")
            os.umask(0o002)
            os.makedirs(partial_dir, exist_ok=True)

            # Save player logs
            for player_id, player in [(1, self.player_1), (2, self.player_2)]:
                if player.history:
                    filename = os.path.join(partial_dir, f"log_player_{player_id}.csv")
                    self._player_log_df(player).to_csv(filename, index=False)
                self._write_raw_calls(player, os.path.join(partial_dir, f"raw_calls_player_{player_id}.jsonl"))

            # Save actions so far
            if self.actions:
                actions_df = pd.DataFrame(self.actions)
                actions_df.to_csv(os.path.join(partial_dir, "game.csv"), index=False)

            # Save config (with real model names + partial marker)
            with open(os.path.join(partial_dir, "config.json"), 'w') as f:
                json.dump(self._build_config(partial=True), f)

        except Exception as e:
            print(f"[WARNING] Failed to save partial logs: {e}")

    def save(self):
        output_path = self._get_output_path()
        os.umask(0o002)
        os.makedirs(output_path, exist_ok=True)

        # Remove partial logs directory if it exists (game completed successfully)
        partial_dir = os.path.join(output_path, ".partial")
        if os.path.exists(partial_dir):
            try:
                shutil.rmtree(partial_dir)
            except Exception as e:
                print(f"[WARNING] Failed to remove partial logs: {e}")

        with open(f"{output_path}/config.json", 'w') as f:
            # Persist all arguments plus date/commit and the real per-player models.
            json.dump(self._build_config(), f)

        self._player_log_df(self.player_1).to_csv(f"{output_path}/log_player_1.csv", index=False)
        self._player_log_df(self.player_2).to_csv(f"{output_path}/log_player_2.csv", index=False)
        self._write_raw_calls(self.player_1, f"{output_path}/raw_calls_player_1.jsonl")
        self._write_raw_calls(self.player_2, f"{output_path}/raw_calls_player_2.jsonl")
        actions_df = pd.DataFrame(self.actions)
        actions_df.to_csv(f"{output_path}/game.csv", index=False)


def get_commit_hash():
    try:
        return subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            stderr=subprocess.DEVNULL
        ).strip().decode("utf-8")
    except subprocess.CalledProcessError:
        return None


def add_ordinal_suffix(n):
    # Special case for 11, 12, 13
    if 11 <= n % 100 <= 13:
        suffix = "th"
    else:
        # Determine the suffix based on the last digit
        last_digit = n % 10
        if last_digit == 1:
            suffix = "st"
        elif last_digit == 2:
            suffix = "nd"
        elif last_digit == 3:
            suffix = "rd"
        else:
            suffix = "th"
    return f"{n}{suffix}"
