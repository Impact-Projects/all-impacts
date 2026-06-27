from __future__ import annotations

from typing import Optional

import typer
from rich.console import Console

from cli.output import CLIContext, print_error, print_info


def install_completion(ctx: CLIContext, shell: str) -> None:
    valid_shells = {"bash", "zsh", "fish", "powershell"}
    if shell not in valid_shells:
        valid = ", ".join(sorted(valid_shells))
        print_error(ctx, f"Unknown shell '{shell}'", suggestion=f"Valid shells: {valid}")
        raise typer.Exit(code=1)
    completion_generators = {
        "bash": _generate_bash_completion,
        "zsh": _generate_zsh_completion,
        "fish": _generate_fish_completion,
        "powershell": _generate_powershell_completion,
    }
    script = completion_generators[shell]()
    ctx.console.print(script)


def _generate_bash_completion() -> str:
    return """# LMDD CLI bash completion
_lmdd_completion() {
    local cur prev words cword
    _init_completion || return

    local resources="model infer train benchmark dataset job config plugin serve"
    local model_actions="load list info unload update"
    local infer_actions="run batch stream"
    local train_actions="start list cancel logs"
    local benchmark_actions="run list compare export"
    local dataset_actions="list info register remove"
    local job_actions="list info cancel logs"
    local config_actions="get set list reset"
    local plugin_actions="list install remove info"
    local serve_actions="start stop status"

    if [[ $cword -eq 1 ]]; then
        COMPREPLY=($(compgen -W "$resources" -- "$cur"))
        return
    fi

    if [[ $cword -eq 2 ]]; then
        case "${words[1]}" in
            model) COMPREPLY=($(compgen -W "$model_actions" -- "$cur")) ;;
            infer) COMPREPLY=($(compgen -W "$infer_actions" -- "$cur")) ;;
            train) COMPREPLY=($(compgen -W "$train_actions" -- "$cur")) ;;
            benchmark) COMPREPLY=($(compgen -W "$benchmark_actions" -- "$cur")) ;;
            dataset) COMPREPLY=($(compgen -W "$dataset_actions" -- "$cur")) ;;
            job) COMPREPLY=($(compgen -W "$job_actions" -- "$cur")) ;;
            config) COMPREPLY=($(compgen -W "$config_actions" -- "$cur")) ;;
            plugin) COMPREPLY=($(compgen -W "$plugin_actions" -- "$cur")) ;;
            serve) COMPREPLY=($(compgen -W "$serve_actions" -- "$cur")) ;;
        esac
        return
    fi

    if [[ $cword -ge 3 ]]; then
        case "${words[1]}.${words[2]}" in
            model.load|model.update)
                COMPREPLY=($(compgen -o plusdirs -f -- "$cur"))
                ;;
            infer.run|infer.batch)
                COMPREPLY=($(compgen -o plusdirs -f -X '!*.jpg' -- "$cur"))
                COMPREPLY+=($(compgen -o plusdirs -f -X '!*.png' -- "$cur"))
                ;;
            config.get|config.set)
                local keys="core.default_model core.quantization core.device core.no_color core.theme api.host api.port api.workers api.max_request_size api.timeout_seconds training.default_epochs training.default_lr training.default_lora_rank training.default_batch_size training.gradient_accumulation_steps training.warmup_ratio training.save_every_n_steps benchmark.default_samples benchmark.save_results benchmark.export_dir plugins.enabled plugins.allow_external plugins.sandbox"
                COMPREPLY=($(compgen -W "$keys" -- "$cur"))
                ;;
        esac
    fi
} &&
complete -F _lmdd_completion lmdd
"""


def _generate_zsh_completion() -> str:
    return """#compdef lmdd
# LMDD CLI zsh completion

_lmdd_commands() {
    local -a commands
    commands=(
        'model:Model lifecycle (load/list/info/unload/update)'
        'infer:Run inference (run/batch/stream)'
        'train:Training job management (start/list/cancel/logs)'
        'benchmark:Benchmarking (run/list/compare/export)'
        'dataset:Dataset management (list/info/register/remove)'
        'job:Async job management (list/info/cancel/logs)'
        'config:Configuration management (get/set/list/reset)'
        'plugin:Plugin management (list/install/remove/info)'
        'serve:API server management (start/stop/status)'
    )
    _describe -t commands 'command' commands
}

_lmdd() {
    local context state state_descr line
    typeset -A opt_args

    _arguments -C \\
        '--json[Output in JSON format]' \\
        '--csv[Output in CSV format]' \\
        '--no-color[Disable ANSI colors]' \\
        '--verbose[-v:Enable verbose output]' \\
        '--config[-c:Path to config file]:config file:_files' \\
        '--theme[-t:Color theme]:theme:(light dark)' \\
        '--help[-h:Show help message]' \\
        '1: :_lmdd_commands' \\
        '*::arg:->args'

    case "$state" in
        args)
            case "$words[1]" in
                model)
                    local -a model_actions
                    model_actions=('load:Load a model from HuggingFace' 'list:List loaded models' 'info:Get model details' 'unload:Unload a model' 'update:Update model config')
                    _describe -t model_actions 'model action' model_actions
                    ;;
                infer)
                    local -a infer_actions
                    infer_actions=('run:Single inference' 'batch:Batch inference' 'stream:Streaming inference')
                    _describe -t infer_actions 'infer action' infer_actions
                    ;;
                train)
                    local -a train_actions
                    train_actions=('start:Start training job' 'list:List training jobs' 'cancel:Cancel training' 'logs:View training logs')
                    _describe -t train_actions 'train action' train_actions
                    ;;
                benchmark)
                    local -a benchmark_actions
                    benchmark_actions=('run:Run benchmarks' 'list:List benchmark runs' 'compare:Compare models' 'export:Export results')
                    _describe -t benchmark_actions 'benchmark action' benchmark_actions
                    ;;
                dataset)
                    local -a dataset_actions
                    dataset_actions=('list:List datasets' 'info:Dataset info' 'register:Register dataset' 'remove:Remove dataset')
                    _describe -t dataset_actions 'dataset action' dataset_actions
                    ;;
                job)
                    local -a job_actions
                    job_actions=('list:List jobs' 'info:Job info' 'cancel:Cancel job' 'logs:Job logs')
                    _describe -t job_actions 'job action' job_actions
                    ;;
                config)
                    local -a config_actions
                    config_actions=('get:Get config value' 'set:Set config value' 'list:List all config' 'reset:Reset to defaults')
                    _describe -t config_actions 'config action' config_actions
                    ;;
                plugin)
                    local -a plugin_actions
                    plugin_actions=('list:List plugins' 'install:Install plugin' 'remove:Remove plugin' 'info:Plugin info')
                    _describe -t plugin_actions 'plugin action' plugin_actions
                    ;;
                serve)
                    local -a serve_actions
                    serve_actions=('start:Start server' 'stop:Stop server' 'status:Server status')
                    _describe -t serve_actions 'serve action' serve_actions
                    ;;
            esac
            ;;
    esac
}

_lmdd "$@"
"""


def _generate_fish_completion() -> str:
    return """# LMDD CLI fish completion
function _lmdd
    set -l resources model infer train benchmark dataset job config plugin serve

    # Global options
    complete -c lmdd -l json -d "Output in JSON format"
    complete -c lmdd -l csv -d "Output in CSV format"
    complete -c lmdd -l no-color -d "Disable ANSI colors"
    complete -c lmdd -s v -l verbose -d "Enable verbose output"
    complete -c lmdd -s c -l config -r -d "Path to config file"
    complete -c lmdd -s t -l theme -r -d "Color theme" -a "light dark"
    complete -c lmdd -s h -l help -d "Show help"

    # Top-level commands
    for resource in $resources
        complete -c lmdd -n "not __fish_seen_subcommand_from $resources" -a $resource
    end

    # Model subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from model" -a "load" -d "Load a model"
    complete -c lmdd -n "__fish_seen_subcommand_from model" -a "list" -d "List loaded models"
    complete -c lmdd -n "__fish_seen_subcommand_from model" -a "info" -d "Get model info"
    complete -c lmdd -n "__fish_seen_subcommand_from model" -a "unload" -d "Unload a model"
    complete -c lmdd -n "__fish_seen_subcommand_from model" -a "update" -d "Update model config"

    # Infer subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from infer" -a "run" -d "Single inference"
    complete -c lmdd -n "__fish_seen_subcommand_from infer" -a "batch" -d "Batch inference"
    complete -c lmdd -n "__fish_seen_subcommand_from infer" -a "stream" -d "Streaming inference"

    # Train subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from train" -a "start" -d "Start training"
    complete -c lmdd -n "__fish_seen_subcommand_from train" -a "list" -d "List training jobs"
    complete -c lmdd -n "__fish_seen_subcommand_from train" -a "cancel" -d "Cancel training"
    complete -c lmdd -n "__fish_seen_subcommand_from train" -a "logs" -d "View training logs"

    # Benchmark subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from benchmark" -a "run" -d "Run benchmarks"
    complete -c lmdd -n "__fish_seen_subcommand_from benchmark" -a "list" -d "List results"
    complete -c lmdd -n "__fish_seen_subcommand_from benchmark" -a "compare" -d "Compare models"
    complete -c lmdd -n "__fish_seen_subcommand_from benchmark" -a "export" -d "Export results"

    # Dataset subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from dataset" -a "list" -d "List datasets"
    complete -c lmdd -n "__fish_seen_subcommand_from dataset" -a "info" -d "Dataset info"
    complete -c lmdd -n "__fish_seen_subcommand_from dataset" -a "register" -d "Register dataset"
    complete -c lmdd -n "__fish_seen_subcommand_from dataset" -a "remove" -d "Remove dataset"

    # Job subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from job" -a "list" -d "List jobs"
    complete -c lmdd -n "__fish_seen_subcommand_from job" -a "info" -d "Job info"
    complete -c lmdd -n "__fish_seen_subcommand_from job" -a "cancel" -d "Cancel job"
    complete -c lmdd -n "__fish_seen_subcommand_from job" -a "logs" -d "View job logs"

    # Config subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from config" -a "get" -d "Get config value"
    complete -c lmdd -n "__fish_seen_subcommand_from config" -a "set" -d "Set config value"
    complete -c lmdd -n "__fish_seen_subcommand_from config" -a "list" -d "List all config"
    complete -c lmdd -n "__fish_seen_subcommand_from config" -a "reset" -d "Reset to defaults"

    # Plugin subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from plugin" -a "list" -d "List plugins"
    complete -c lmdd -n "__fish_seen_subcommand_from plugin" -a "install" -d "Install plugin"
    complete -c lmdd -n "__fish_seen_subcommand_from plugin" -a "remove" -d "Remove plugin"
    complete -c lmdd -n "__fish_seen_subcommand_from plugin" -a "info" -d "Plugin info"

    # Serve subcommands
    complete -c lmdd -n "__fish_seen_subcommand_from serve" -a "start" -d "Start server"
    complete -c lmdd -n "__fish_seen_subcommand_from serve" -a "stop" -d "Stop server"
    complete -c lmdd -n "__fish_seen_subcommand_from serve" -a "status" -d "Server status"
end
"""


def _generate_powershell_completion() -> str:
    return '@(
    "model",
    "infer",
    "train",
    "benchmark",
    "dataset",
    "job",
    "config",
    "plugin",
    "serve"
) | ForEach-Object {
    Register-ArgumentCompleter -Native -CommandName lmdd -ScriptBlock {
        param($wordToComplete, $commandAst, $cursorPosition)
        $allCommands = @("model", "infer", "train", "benchmark", "dataset", "job", "config", "plugin", "serve")
        $actions = @{
            "model" = @("load", "list", "info", "unload", "update")
            "infer" = @("run", "batch", "stream")
            "train" = @("start", "list", "cancel", "logs")
            "benchmark" = @("run", "list", "compare", "export")
            "dataset" = @("list", "info", "register", "remove")
            "job" = @("list", "info", "cancel", "logs")
            "config" = @("get", "set", "list", "reset")
            "plugin" = @("list", "install", "remove", "info")
            "serve" = @("start", "stop", "status")
        }
        $words = $commandAst.CommandElements | ForEach-Object { $_.Value }
        $wordCount = $words.Count
        if ($wordCount -eq 1) {
            $allCommands | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
                [System.Management.Automation.CompletionResult]::new($_, $_, "ParameterValue", $_)
            }
        } elseif ($wordCount -eq 2) {
            $cmd = $words[1]
            if ($actions.ContainsKey($cmd)) {
                $actions[$cmd] | Where-Object { $_ -like "$wordToComplete*" } | ForEach-Object {
                    [System.Management.Automation.CompletionResult]::new($_, $_, "ParameterValue", $_)
                }
            }
        }
    }
}
'
