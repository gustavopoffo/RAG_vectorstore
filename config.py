"""Configurações do projeto RAG"""
import os
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict
from typing import Optional
import sys
from dotenv import load_dotenv

# Carrega o arquivo .env ANTES de definir a classe Settings
env_file_path = Path(".env")

env_file_to_use = None
env_loaded = None

if env_file_path.exists():
    load_dotenv(env_file_path, override=True)
    env_file_to_use = str(env_file_path)
    env_loaded = ".env"
    print("Carregando configuracoes de: .env")
else:
    env_example = Path(".env.example")
    if env_example.exists():
        print("\n" + "="*60)
        print("AVISO: Arquivo .env nao encontrado!")
        print("="*60)
        print("Para corrigir:")
        print(f"  1. Copie .env.example para .env")
        print(f"  2. Edite o arquivo e preencha suas chaves de API")
        print(f"  3. Veja PASSO_A_PASSO.md para instruções detalhadas")
        print("="*60 + "\n")
    else:
        print("\n" + "="*60)
        print("AVISO: Arquivo .env nao encontrado!")
        print("="*60)
        print("📝 Crie um arquivo .env com as seguintes variáveis:")
        print("  OPENAI_API_KEY=sua-chave-openai")
        print("  SUPABASE_URL=sua-url-supabase")
        print("  SUPABASE_KEY=sua-chave-supabase")
        print("  EMBEDDING_MODEL=text-embedding-3-small")
        print("  CHUNK_SIZE=1000")
        print("  CHUNK_OVERLAP=200")
        print("  EUTBEM_WEBSITE_URL=https://www.eutbem.com.br")
        print("="*60 + "\n")


class Settings(BaseSettings):
    """Configurações da aplicação"""
    
    # OpenAI
    openai_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    
    # Supabase
    supabase_url: str = ""
    supabase_key: str = ""
    
    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 200
    
    # Website
    eutbem_website_url: str = "https://www.eutbem.com.br"
    
    # Paths
    pdfs_directory: str = "pdfs"
    documents_directory: str = "documents"
    
    model_config = SettingsConfigDict(
        env_file=env_file_to_use,  # Agora env_file_to_use já está definido acima
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    def validate(self):
        """Valida se as configurações obrigatórias estão preenchidas"""
        errors = []
        
        if not self.openai_api_key or self.openai_api_key.startswith("your_"):
            errors.append("OPENAI_API_KEY não configurada no arquivo .env")
        
        if not self.supabase_url or self.supabase_url.startswith("your_"):
            errors.append("SUPABASE_URL não configurada no arquivo .env")
        
        if not self.supabase_key or self.supabase_key.startswith("your_"):
            errors.append("SUPABASE_KEY não configurada no arquivo .env")
        
        if errors:
            print("\n" + "="*60)
            print("ERRO: Configuracoes faltando!")
            print("="*60)
            for error in errors:
                print(f"  • {error}")
            print("\n📝 Para corrigir:")
            print("  1. Verifique se o arquivo .env existe")
            print("  2. Verifique se todas as variáveis estão preenchidas")
            print("  3. Veja PASSO_A_PASSO.md para mais detalhes")
            print("="*60 + "\n")
            return False
        
        return True


# Instância global de configurações
try:
    settings = Settings()
    # Valida as configurações
    if not settings.validate():
        sys.exit(1)
    if env_loaded:
        print("Configuracoes validadas com sucesso!")
except Exception as e:
    print(f"\nERRO: Erro ao carregar configuracoes: {str(e)}\n")
    import traceback
    traceback.print_exc()
    sys.exit(1)
