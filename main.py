"""Script principal para processar documentos e popular o RAG"""
import os
import sys
import argparse
from pathlib import Path
from config import settings
from pdf_processor import PDFProcessor
from web_scraper import WebScraper
from chunker import IntelligentChunker
from embeddings import EmbeddingGenerator
from supabase_client import SupabaseClient
import logging

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Variável global para controlar substituição de chunks
_replace_existing_chunks = False


def process_pdfs():
    """Processa PDFs da pasta pdfs/"""
    pdfs_dir = Path(settings.pdfs_directory)
    
    if not pdfs_dir.exists():
        logger.warning(f"Diretório {pdfs_dir} não existe. Criando...")
        pdfs_dir.mkdir(parents=True, exist_ok=True)
        logger.info("Coloque os PDFs na pasta 'pdfs/' e execute novamente")
        return []
    
    pdf_files = list(pdfs_dir.glob("*.pdf"))
    if not pdf_files:
        logger.warning(f"Nenhum PDF encontrado em {pdfs_dir}")
        return []
    
    logger.info(f"Processando {len(pdf_files)} arquivos PDF...")
    processor = PDFProcessor()
    documents = processor.process_directory(str(pdfs_dir))
    
    return documents


def process_website():
    """Processa conteúdo do site da EUTBEM"""
    logger.info("Fazendo scraping do site da EUTBEM...")
    scraper = WebScraper(settings.eutbem_website_url)
    
    # URLs específicas do site da EUTBEM
    # Adicione ou remova URLs conforme necessário
    specific_urls = [
        "https://www.eutbem.com.br/",
        "https://www.eutbem.com.br/perguntas-frequentes/",
        "https://www.eutbem.com.br/quem-somos/",
        "https://www.eutbem.com.br/o-que-e-consorcio-de-servicos/",
        "https://www.eutbem.com.br/cota-contemplada-e-agora-entenda-como-funciona-o-processo-de-contemplacao/",
        "https://www.eutbem.com.br/parcelas-de-consorcio-que-cabem-no-seu-bolso-e-nada-de-juros-so-podia-ser-eutbem/",
        "https://www.eutbem.com.br/como-utilizar-o-consorcio-para-faculdade-viabilize-seus-estudos-sem-prejudicar-a-saude-financeira/",
        "https://www.eutbem.com.br/como-aumentar-a-chance-de-ser-contemplado-no-consorcio/"
    ]
    
    logger.info(f"Tentando processar {len(specific_urls)} URLs específicas...")
    documents = scraper.scrape_specific_pages(specific_urls)
    
    successful = len(documents)
    failed = len(specific_urls) - successful
    if failed > 0:
        logger.warning(f"{failed} URL(s) não puderam ser processadas (páginas não encontradas ou inacessíveis)")
    logger.info(f"✅ {successful} página(s) processada(s) com sucesso")
    
    # Se não encontrar muitas páginas, faz scraping geral para encontrar mais conteúdo
    if len(documents) < 5:
        logger.info("Poucas páginas encontradas. Fazendo scraping geral do site para encontrar mais conteúdo...")
        more_docs = scraper.scrape_site(max_pages=30)
        documents.extend(more_docs)
        logger.info(f"Adicionadas {len(more_docs)} páginas do scraping geral")
    
    logger.info(f"Total de {len(documents)} páginas processadas do site")
    return documents


def main(replace_existing: bool = False):
    """Função principal"""
    global _replace_existing_chunks
    
    logger.info("=== Iniciando processamento RAG para EUTBEM ===")
    
    # As configurações já são validadas automaticamente no config.py
    logger.info("✅ Configurações validadas com sucesso")
    
    # Inicializa componentes
    chunker = IntelligentChunker(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap
    )
    
    embedding_generator = EmbeddingGenerator(
        api_key=settings.openai_api_key,
        model=settings.embedding_model
    )
    
    supabase = SupabaseClient(
        url=settings.supabase_url,
        key=settings.supabase_key
    )
    
    # Processa documentos
    all_documents = []
    
    # Processa PDFs
    pdf_documents = process_pdfs()
    if pdf_documents:
        logger.info(f"✅ {len(pdf_documents)} PDF(s) processado(s) com sucesso")
        all_documents.extend(pdf_documents)
    else:
        logger.warning("⚠️ Nenhum PDF foi processado com sucesso")
    
    # Processa website
    website_documents = process_website()
    all_documents.extend(website_documents)
    
    if not all_documents:
        logger.error("Nenhum documento processado. Verifique se há PDFs ou se o site está acessível.")
        sys.exit(1)
    
    logger.info(f"Total de {len(all_documents)} documentos processados")
    
    # Faz chunking
    logger.info("Fazendo chunking dos documentos...")
    chunks = chunker.chunk_documents(all_documents)
    
    # Refina chunks
    logger.info("Refinando chunks...")
    refined_chunks = chunker.refine_chunks(chunks)
    
    # Gera embeddings
    logger.info("Gerando embeddings...")
    chunks_with_embeddings = embedding_generator.add_embeddings_to_chunks(refined_chunks)
    
    # Remove chunks sem embeddings
    valid_chunks = [c for c in chunks_with_embeddings if c.get("embedding")]
    logger.info(f"{len(valid_chunks)} chunks válidos com embeddings")
    
    # Insere no Supabase
    logger.info("Inserindo chunks no Supabase...")
    
    # Usa parâmetro ou variável global para controlar substituição
    use_replace = replace_existing or _replace_existing_chunks
    
    if use_replace:
        logger.info("Modo: Substituindo chunks existentes das mesmas fontes")
        result = supabase.insert_chunks_with_deduplication(valid_chunks, replace_existing=True)
    else:
        logger.info("Modo: Evitando duplicatas (chunks existentes não serão reinseridos)")
        result = supabase.insert_chunks_with_deduplication(valid_chunks, replace_existing=False)
    
    # Estatísticas
    stats = supabase.get_stats()
    
    # Relatório detalhado
    logger.info("\n" + "=" * 60)
    if result.get('is_substitution', False):
        logger.info("           === SUBSTITUIÇÃO DE DOCUMENTOS ===")
    else:
        logger.info("           === INSERÇÃO DE DOCUMENTOS ===")
    logger.info("=" * 60)
    logger.info(f"Documentos processados: {len(all_documents)}")
    logger.info(f"Chunks criados:        {len(valid_chunks)}")
    logger.info("-" * 60)
    
    if result.get('is_substitution', False):
        logger.info(f"Chunks removidos (antigos):  {result.get('removed', 0)}")
        logger.info(f"Chunks inseridos (novos):    {result.get('inserted', 0)}")
        diff = result.get('inserted', 0) - result.get('removed', 0)
        if diff > 0:
            logger.info(f"Diferença:                   +{diff} chunks")
        elif diff < 0:
            logger.info(f"Diferença:                   {diff} chunks")
        else:
            logger.info(f"Diferença:                   0 (mesma quantidade)")
    else:
        logger.info(f"Chunks inseridos:            {result.get('inserted', 0)}")
        if result.get('skipped', 0) > 0:
            logger.info(f"Chunks já existentes:        {result.get('skipped', 0)}")
    
    logger.info("-" * 60)
    logger.info(f"Total de chunks no banco:      {stats.get('total_chunks', 0)}")
    if stats.get('by_source_type'):
        logger.info("Por tipo de fonte:")
        for source_type, count in stats.get('by_source_type', {}).items():
            logger.info(f"  - {source_type}: {count}")
    logger.info("=" * 60 + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Processa documentos e popula o RAG")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Substitui chunks existentes das mesmas fontes (remove e reinsere)"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove TODOS os chunks antes de inserir (CUIDADO!)"
    )
    
    args = parser.parse_args()
    
    # Se --clean, remove tudo antes
    if args.clean:
        logger.warning("⚠️  MODO LIMPEZA TOTAL ATIVADO - Todos os chunks serão removidos!")
        response = input("Tem certeza que deseja remover TODOS os chunks? (digite 'sim' para confirmar): ")
        if response.lower() == 'sim':
            supabase = SupabaseClient(
                url=settings.supabase_url,
                key=settings.supabase_key
            )
            supabase.delete_all_chunks()
            logger.info("Todos os chunks foram removidos. Continuando com o processamento...")
        else:
            logger.info("Operação cancelada.")
            sys.exit(0)
    
    # Define se deve substituir chunks existentes e chama main
    main(replace_existing=args.replace)
