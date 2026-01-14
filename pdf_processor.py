"""Processamento de PDFs usando Docling - Conversão direta para Markdown"""
import os
from pathlib import Path
from typing import List, Dict, Any, Optional
from docling.document_converter import DocumentConverter
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class PDFProcessor:
    """Processador de PDFs usando Docling com conversão direta para Markdown"""
    
    def __init__(self):
        """Inicializa o processador com DocumentConverter"""
        try:
            self.converter = DocumentConverter()
            logger.info("DocumentConverter inicializado com sucesso")
        except Exception as e:
            logger.error(f"Erro ao inicializar DocumentConverter: {str(e)}")
            raise
    
    def process_pdf(self, pdf_path: str) -> Optional[Dict[str, Any]]:
        """
        Processa um PDF convertendo para Markdown usando Docling
        
        Args:
            pdf_path: Caminho para o arquivo PDF
            
        Returns:
            Dicionário com conteúdo em Markdown e metadados, ou None em caso de erro
        """
        try:
            pdf_file = Path(pdf_path)
            if not pdf_file.exists():
                logger.error(f"PDF não encontrado: {pdf_path}")
                return None
            
            logger.info(f"Processando PDF: {pdf_file.name}")
            
            # Converte o PDF usando Docling
            result = self.converter.convert(str(pdf_path))
            document = result.document
            
            # Converte diretamente para Markdown usando o método nativo do Docling
            # include_annotations=True: inclui descrições de imagens se disponíveis
            # enable_chart_tables=True: converte gráficos em tabelas Markdown quando possível
            markdown_content = document.export_to_markdown(
                include_annotations=True,
                enable_chart_tables=True,
            )
            
            # Verifica se o conteúdo é válido
            if not markdown_content or len(markdown_content.strip()) < 50:
                logger.warning(f"PDF {pdf_file.name} gerou Markdown muito curto ({len(markdown_content) if markdown_content else 0} chars)")
                return None
            
            # Extrai metadados do documento
            metadata = self._extract_metadata(document, pdf_path)
            
            logger.info(f"✅ PDF processado: {len(markdown_content)} caracteres em Markdown")
            
            return {
                "content": markdown_content,
                "metadata": metadata
            }
            
        except Exception as e:
            logger.error(f"Erro ao processar PDF {os.path.basename(pdf_path)}: {str(e)}")
            import traceback
            logger.debug(traceback.format_exc())
            return None
    
    def _extract_metadata(self, document, pdf_path: str) -> Dict[str, Any]:
        """
        Extrai metadados do documento Docling
        
        Args:
            document: DoclingDocument
            pdf_path: Caminho do arquivo PDF
            
        Returns:
            Dicionário com metadados
        """
        metadata = {
            "source": str(pdf_path),
            "filename": os.path.basename(pdf_path),
            "source_type": "pdf",
        }
        
        # Conta páginas
        if hasattr(document, 'pages') and document.pages:
            metadata["pages"] = len(document.pages)
        else:
            metadata["pages"] = 0
        
        # Verifica se tem tabelas
        metadata["has_tables"] = False
        if hasattr(document, 'tables') and document.tables:
            metadata["has_tables"] = len(document.tables) > 0
            metadata["num_tables"] = len(document.tables)
        
        # Verifica se tem imagens
        metadata["has_images"] = False
        num_pictures = 0
        num_annotated_pictures = 0
        if hasattr(document, 'pictures') and document.pictures:
            pictures = document.pictures
            if isinstance(pictures, dict):
                num_pictures = len(pictures)
                pictures_iter = pictures.values()
            else:
                num_pictures = len(pictures) if pictures else 0
                pictures_iter = pictures if pictures else []
            
            metadata["has_images"] = num_pictures > 0
            metadata["num_images"] = num_pictures
            
            # Conta imagens com anotações
            for pic in pictures_iter:
                if hasattr(pic, "annotations") and pic.annotations:
                    num_annotated_pictures += 1
            metadata["num_annotated_images"] = num_annotated_pictures
        
        return metadata
    
    def process_directory(self, directory: str) -> List[Dict[str, Any]]:
        """
        Processa todos os PDFs de um diretório
        
        Args:
            directory: Caminho para o diretório com PDFs
            
        Returns:
            Lista de documentos processados (sem None)
        """
        pdf_dir = Path(directory)
        if not pdf_dir.exists():
            logger.warning(f"Diretório não existe: {directory}")
            return []
        
        pdf_files = list(pdf_dir.glob("*.pdf"))
        if not pdf_files:
            logger.warning(f"Nenhum PDF encontrado em {directory}")
            return []
        
        logger.info(f"Encontrados {len(pdf_files)} arquivos PDF")
        
        results = []
        successful = 0
        failed = 0
        
        for pdf_file in pdf_files:
            try:
                result = self.process_pdf(str(pdf_file))
                if result:
                    results.append(result)
                    successful += 1
                else:
                    failed += 1
                    logger.warning(f"⚠️  {pdf_file.name} não foi processado")
            except Exception as e:
                failed += 1
                logger.error(f"Erro ao processar {pdf_file.name}: {str(e)}")
                continue
        
        logger.info(f"Processamento concluído: {successful} sucesso, {failed} falhas")
        return results
