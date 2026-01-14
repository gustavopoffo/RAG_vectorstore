# RAG System para EUTBEM

Sistema de RAG (Retrieval-Augmented Generation) para processar documentos PDF e conteúdo do site da EUTBEM, empresa de consórcios.

## Características

- ✅ Processamento inteligente de PDFs usando **Docling** para estruturação otimizada
- ✅ Web scraping do site da EUTBEM
- ✅ Chunking inteligente com preservação de contexto
- ✅ Geração de embeddings com OpenAI
- ✅ Armazenamento no Supabase
- ✅ Integração direta com Supabase via n8n

## Instalação

1. Clone o repositório
2. Crie um ambiente virtual:
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# ou
venv\Scripts\activate  # Windows
```

3. Instale as dependências:
```bash
pip install -r requirements.txt
```

4. Configure as variáveis de ambiente:
```bash
# Crie um arquivo .env na raiz do projeto com:
OPENAI_API_KEY=sua-chave-openai
SUPABASE_URL=sua-url-supabase
SUPABASE_KEY=sua-chave-supabase
EMBEDDING_MODEL=text-embedding-3-small
CHUNK_SIZE=1000
CHUNK_OVERLAP=200
EUTBEM_WEBSITE_URL=https://www.eutbem.com.br
```

## Configuração

### 1. OpenAI
Obtenha sua API key em: https://platform.openai.com/api-keys

### 2. Supabase
1. Crie um projeto no Supabase: https://supabase.com
2. Obtenha a URL e a chave anônima do projeto
3. Execute o SQL de criação da tabela no SQL Editor do Supabase (veja seção "Configuração do Supabase" abaixo)

## Uso

### Processar documentos

1. Coloque os PDFs na pasta `pdfs/`:
```bash
mkdir pdfs
# Copie seus PDFs para esta pasta
```

2. Execute o processamento:
```bash
python main.py
```

## Estrutura do Projeto

```
RAG/
├── main.py                 # Script principal de processamento
├── config.py              # Configurações
├── pdf_processor.py       # Processamento de PDFs com Docling
├── web_scraper.py         # Web scraping do site
├── chunker.py             # Sistema de chunking inteligente
├── embeddings.py          # Geração de embeddings
├── supabase_client.py     # Integração com Supabase
├── pdfs/                  # Pasta para PDFs
├── requirements.txt       # Dependências
└── .env                   # Variáveis de ambiente (não versionado)
```

## Integração com n8n

O sistema está configurado para integração direta com Supabase. No n8n:

1. Use o nó **"Supabase"** → **"Retrieve Documents"**
2. Configure a função RPC: `match_chunks`
3. O n8n gerará automaticamente o embedding da query e buscará chunks relevantes
4. Use os chunks retornados como contexto para o OpenAI

## Variáveis de Ambiente

O arquivo `.env` deve conter as seguintes variáveis:

- `OPENAI_API_KEY` - Chave da API OpenAI (obrigatório)
- `SUPABASE_URL` - URL do projeto Supabase (obrigatório)
- `SUPABASE_KEY` - Chave anônima do Supabase (obrigatório)
- `EMBEDDING_MODEL` - Modelo de embedding (padrão: `text-embedding-3-small`)
- `CHUNK_SIZE` - Tamanho dos chunks (padrão: `1000`)
- `CHUNK_OVERLAP` - Sobreposição entre chunks (padrão: `200`)
- `EUTBEM_WEBSITE_URL` - URL base do site (padrão: `https://www.eutbem.com.br`)

## Configuração do Supabase

Para usar o sistema, você precisa criar a tabela e função RPC no Supabase:

1. Acesse o SQL Editor do seu projeto Supabase
2. Execute o SQL para criar a tabela `rag_chunks` e a função `match_chunks`
3. A função deve ter a assinatura: `match_chunks(query_embedding vector(1536), match_count int DEFAULT 10, filter jsonb DEFAULT '{}'::jsonb)`
