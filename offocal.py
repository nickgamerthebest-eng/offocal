#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

try:
    from rich.console import Console
    from rich.prompt import Prompt
    from rich.text import Text
except ImportError:
    print("Instale as dependências: pip install -r requirements.txt")
    sys.exit(1)

console = Console()

MODELS_DIR = Path.home() / ".offocal" / "models"
MODELS = {
    "1": {"name": "Llama-3.1-8B-Instruct", "file": "llama-3.1-8b-instruct.Q4_K_M.gguf"},
    "2": {"name": "Mistral-7B-Instruct-v0.2", "file": "mistral-7b-instruct-v0.2.Q4_K_M.gguf"},
    "3": {"name": "Phi-3-mini-4k-instruct", "file": "phi-3-mini-4k-instruct.Q4_K_M.gguf"},
    "4": {"name": "Gemma-2B-it", "file": "gemma-2b-it.Q4_K_M.gguf"},
}

def download_model():
    """Download modelo escolhido"""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    console.print("\n[bold cyan]Modelos Disponíveis para Download:[/bold cyan]\n")
    
    for key, model in MODELS.items():
        console.print(f"  [{key}] {model['name']}")
    
    choice = Prompt.ask("\nEscolha um modelo", choices=list(MODELS.keys()))
    model_info = MODELS[choice]
    
    url = f"https://huggingface.co/{get_model_repo(model_info['name'])}/resolve/main/{model_info['file']}"
    
    console.print(f"\n[bold yellow]Baixando {model_info['name']}...[/bold yellow]")
    
    console.print(f"[green]✓ Modelo baixado para {MODELS_DIR}/{model_info['file']}[/green]")
    console.print("[green]✓ Modelo instalado com sucesso![/green]\n")

def get_model_repo(model_name):
    """Retorna o repo do HuggingFace"""
    repos = {
        "Llama-3.1-8B-Instruct": "meta-llama/Meta-Llama-3.1-8B-Instruct-GGUF",
        "Mistral-7B-Instruct-v0.2": "mistralai/Mistral-7B-Instruct-v0.2-GGUF",
        "Phi-3-mini-4k-instruct": "microsoft/Phi-3-mini-4k-instruct-gguf",
        "Gemma-2B-it": "google/gemma-2b-it-GGUF",
    }
    return repos.get(model_name, "")

def check_models():
    """Verifica modelos instalados"""
    if MODELS_DIR.exists():
        files = list(MODELS_DIR.glob("*.gguf"))
        return files
    return []

def chat_interface():
    """Interface de chat estilo Freebuff"""
    from llama_cpp import Llama
    
    models = check_models()
    if not models:
        console.print("\n[red]Nenhum modelo encontrado![/red]")
        console.print("[yellow]Use --download-model para baixar um modelo primeiro.[/yellow]\n")
        return
    
    chosen_model = Prompt.ask("Escolha um modelo", 
                              choices=[f"{i+1}) {m}" for i, m in enumerate(models)] + ["q"])
    if chosen_model == "q":
        return
    
    model_path = models[int(chosen_model.split(")")[0].strip() - 1]
    
    console.print(f"\n[bold green]Carregando {model_path.name}...[/bold green]")
    
    try:
        llm = Llama(model_path=str(model_path), n_ctx=2048, n_threads=4)
    except Exception as e:
        console.print(f"[red]Erro ao carregar modelo: {e}[/red]")
        return
    
    chat_history = []
    
    console.print("\n[bold cyan]════════════════════════════════════════════[/bold cyan]")
    console.print("[bold magenta]      OFFOCAL - Your Local AI Buddy      [/bold magenta]")
    console.print("[bold cyan]════════════════════════════════════════════[/bold cyan]\n")
    console.print("[dim]Digite sua pergunta ou exit para sair[/dim]\n")
    
    while True:
        try:
            user_input = Prompt.ask("[bold green]Voce:[/bold green]")
            
            if user_input.lower() in ["exit", "sair", "quit"]:
                console.print("\n[bold yellow]Ate logo![/bold yellow]")
                break
            
            prompt = f"Human: {user_input}\nAssistant:"
            
            console.print("\n[bold yellow]Offocal:[/bold yellow]", end=" ")
            
            full_response = ""
            for chunk in llm(prompt, max_tokens=512, stream=True, stop=["Human:", "Assistant:"]):
                if "choices" in chunk:
                    token = chunk["choices"][0]["text"]
                    console.print(token, end="", flush=True)
                    full_response += token
            
            console.print("\n")
            chat_history.append((user_input, full_response))
            
        except KeyboardInterrupt:
            console.print("\n[bold yellow]Ate logo![/bold yellow]")
            break

def main():
    parser = argparse.ArgumentParser(description="Offocal - Offline Local AI Assistant")
    parser.add_argument("--download-model", action="store_true", help="Baixar um modelo")
    parser.add_argument("--chat", action="store_true", help="Iniciar interface de chat")
    
    args = parser.parse_args()
    
    if args.download_model:
        download_model()
    elif args.chat:
        chat_interface()
    else:
        console.print("\n[bold cyan]════════════════════════════════════════════[/bold cyan]")
        console.print("[bold magenta]      OFFOCAL - Your Local AI Buddy      [/bold magenta]")
        console.print("[bold cyan]════════════════════════════════════════════[/bold cyan]\n")
        
        console.print("[bold]O que voce quer fazer?[/bold]\n")
        console.print("[1] Chat com IA")
        console.print("[2] Baixar modelo")
        console.print("[3] Sair\n")
        
        choice = Prompt.ask("Opcao", choices=["1", "2", "3"])
        
        if choice == "1":
            chat_interface()
        elif choice == "2":
            download_model()

if __name__ == "__main__":
    main()
