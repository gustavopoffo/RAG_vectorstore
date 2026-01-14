"""Sistema de chunking inteligente para preservar contexto"""
from typing import List, Dict, Any
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
import re
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IntelligentChunker:
    """Chunker inteligente que preserva contexto e estrutura, mantendo perguntas com respostas"""
    
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Inicializa o chunker
        
        Args:
            chunk_size: Tamanho máximo do chunk em caracteres
            chunk_overlap: Sobreposição entre chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        
        # Usa RecursiveCharacterTextSplitter com separadores otimizados
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=[
                "\n\n\n\n",  # Seções grandes
                "\n\n\n",    # Seções
                "\n\n",      # Parágrafos
                "\n",        # Linhas
                ". ",        # Frases
                " ",         # Palavras
                ""           # Caracteres
            ]
        )
        
        # Tokenizer para contar tokens
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            self.tokenizer = None
    
    def chunk_document(self, content: str, metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        Divide um documento em chunks inteligentes, preservando perguntas e respostas
        
        Args:
            content: Conteúdo do documento
            metadata: Metadados do documento
            
        Returns:
            Lista de chunks com metadados
        """
        # Primeiro, tenta dividir por seções/perguntas
        sections = self._split_by_sections(content)
        
        # Se não encontrou seções claras, usa o método padrão
        if len(sections) <= 1:
            sections = [content]
        
        # Processa cada seção
        all_chunks = []
        chunk_index = 0
        
        for section in sections:
            section = section.strip()
            if not section or len(section) < 50:
                continue
            
            # Se a seção é pequena, adiciona como chunk único
            if len(section) <= self.chunk_size:
                chunk_metadata = {
                    **metadata,
                    "chunk_index": chunk_index,
                    "chunk_size": len(section),
                    "chunk_tokens": self._count_tokens(section),
                    "is_complete_section": True
                }
                all_chunks.append({
                    "content": section,
                    "metadata": chunk_metadata
                })
                chunk_index += 1
            else:
                # Se a seção é grande, divide mas mantém contexto
                section_chunks = self._split_large_section(section, chunk_index, metadata)
                all_chunks.extend(section_chunks)
                chunk_index += len(section_chunks)
        
        # Atualiza total_chunks
        for chunk in all_chunks:
            chunk["metadata"]["total_chunks"] = len(all_chunks)
        
        logger.info(f"Documento dividido em {len(all_chunks)} chunks inteligentes")
        return all_chunks
    
    def _split_by_sections(self, text: str) -> List[str]:
        """Divide o texto em seções baseado em padrões"""
        sections = []
        
        # Padrões de início de seção/pergunta
        section_patterns = [
            r'\n\s*[0-9]+[\.\)]\s+[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ]',  # "1. Pergunta" ou "1) Pergunta"
            r'\n\s*[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][^\.]{2,50}\?\s*\n',  # Perguntas terminadas em ?
            r'\n\s*[A-ZÁÀÂÃÉÊÍÓÔÕÚÇ][^\.]{5,100}:\s*\n',  # Títulos seguidos de :
            r'\n\s*CAPÍTULO\s+[IVX0-9]+',  # Capítulos
            r'\n\s*SEÇÃO\s+[IVX0-9]+',     # Seções
        ]
        
        # Tenta encontrar seções
        split_points = [0]
        for pattern in section_patterns:
            matches = list(re.finditer(pattern, text, re.MULTILINE | re.IGNORECASE))
            for match in matches:
                pos = match.start()
                # Adiciona se não está muito próximo de outro ponto
                if pos > split_points[-1] + 100:
                    split_points.append(pos)
        
        # Adiciona o final
        split_points.append(len(text))
        
        # Cria seções
        for i in range(len(split_points) - 1):
            start = split_points[i]
            end = split_points[i + 1]
            section = text[start:end].strip()
            if section:
                sections.append(section)
        
        return sections if len(sections) > 1 else [text]
    
    def _split_large_section(self, section: str, start_index: int, base_metadata: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Divide uma seção grande mantendo contexto de perguntas/respostas"""
        chunks = []
        
        # Tenta dividir por parágrafos primeiro
        paragraphs = re.split(r'\n\s*\n+', section)
        
        current_chunk = ""
        chunk_idx = start_index
        
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            
            # Se adicionar este parágrafo excederia o tamanho
            if current_chunk and len(current_chunk) + len(para) + 2 > self.chunk_size:
                # Salva o chunk atual
                if current_chunk:
                    chunk_metadata = {
                        **base_metadata,
                        "chunk_index": chunk_idx,
                        "chunk_size": len(current_chunk),
                        "chunk_tokens": self._count_tokens(current_chunk),
                        "is_complete_section": False
                    }
                    chunks.append({
                        "content": current_chunk.strip(),
                        "metadata": chunk_metadata
                    })
                    chunk_idx += 1
                # Inicia novo chunk
                current_chunk = para
            
            # Se o parágrafo sozinho é muito grande, divide com overlap
            elif len(para) > self.chunk_size:
                # Salva chunk atual se existir
                if current_chunk:
                    chunk_metadata = {
                        **base_metadata,
                        "chunk_index": chunk_idx,
                        "chunk_size": len(current_chunk),
                        "chunk_tokens": self._count_tokens(current_chunk),
                        "is_complete_section": False
                    }
                    chunks.append({
                        "content": current_chunk.strip(),
                        "metadata": chunk_metadata
                    })
                    chunk_idx += 1
                    current_chunk = ""
                
                # Divide o parágrafo grande
                para_chunks = self.text_splitter.split_text(para)
                for para_chunk in para_chunks:
                    chunk_metadata = {
                        **base_metadata,
                        "chunk_index": chunk_idx,
                        "chunk_size": len(para_chunk),
                        "chunk_tokens": self._count_tokens(para_chunk),
                        "is_complete_section": False
                    }
                    chunks.append({
                        "content": para_chunk.strip(),
                        "metadata": chunk_metadata
                    })
                    chunk_idx += 1
            else:
                # Adiciona ao chunk atual
                if current_chunk:
                    current_chunk += "\n\n" + para
                else:
                    current_chunk = para
        
        # Adiciona o último chunk
        if current_chunk:
            chunk_metadata = {
                **base_metadata,
                "chunk_index": chunk_idx,
                "chunk_size": len(current_chunk),
                "chunk_tokens": self._count_tokens(current_chunk),
                "is_complete_section": False
            }
            chunks.append({
                "content": current_chunk.strip(),
                "metadata": chunk_metadata
            })
        
        return chunks
    
    def chunk_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Divide múltiplos documentos em chunks
        
        Args:
            documents: Lista de documentos com 'content' e 'metadata'
            
        Returns:
            Lista de todos os chunks
        """
        all_chunks = []
        
        for doc in documents:
            try:
                chunks = self.chunk_document(
                    doc.get("content", ""),
                    doc.get("metadata", {})
                )
                all_chunks.extend(chunks)
            except Exception as e:
                logger.error(f"Erro ao fazer chunk do documento: {str(e)}")
                continue
        
        logger.info(f"Total de {len(all_chunks)} chunks criados de {len(documents)} documentos")
        return all_chunks
    
    def _count_tokens(self, text: str) -> int:
        """Conta tokens no texto"""
        if self.tokenizer:
            try:
                return len(self.tokenizer.encode(text))
            except:
                pass
        # Fallback: aproximação de 1 token = 4 caracteres
        return len(text) // 4
    
    def refine_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Refina chunks removendo muito pequenos ou muito grandes
        
        Args:
            chunks: Lista de chunks
            
        Returns:
            Lista de chunks refinados
        """
        refined = []
        min_size = 50  # Chunks muito pequenos são descartados
        
        for chunk in chunks:
            content = chunk.get("content", "")
            if len(content) >= min_size:
                # Limpa o conteúdo
                cleaned_content = self._clean_content(content)
                if cleaned_content:
                    chunk["content"] = cleaned_content
                    refined.append(chunk)
        
        logger.info(f"Chunks refinados: {len(refined)} de {len(chunks)}")
        return refined
    
    def _clean_content(self, text: str) -> str:
        """Limpa o conteúdo do chunk, removendo metadata técnica, HTML e preservando formatação Markdown"""
        if not text:
            return ""
        
        cleaned = text
        
        # Remove representações de objetos Python que possam ter sobrado
        patterns_to_remove = [
            r'BoundingBox\([^)]*\)',
            r'TableCell\([^)]*\)',
            r'bbox=[^,\s]+',
            r'(row|col)_span=\d+',
            r'(start|end)_(row|col)_offset_idx=\d+',
            r'(column|row)_header=(True|False)',
            r'row_section=(True|False)',
            r'fillable=(True|False)',
            r'coord_origin=[^,\s)]+',
            r'[ltrb]=\d+\.?\d*',
            r'<CoordOrigin\.[^>]+>',
        ]
        
        for pattern in patterns_to_remove:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove tags HTML (mas preserva Markdown)
        # Remove atributos HTML comuns (rowspan, colspan, etc.)
        html_attributes = [
            r'rowspan\s*=\s*["\']?\d+["\']?',
            r'colspan\s*=\s*["\']?\d+["\']?',
            r'style\s*=\s*["\'][^"\']*["\']',
            r'class\s*=\s*["\'][^"\']*["\']',
            r'id\s*=\s*["\'][^"\']*["\']',
            r'width\s*=\s*["\']?[\d%]+["\']?',
            r'height\s*=\s*["\']?[\d%]+["\']?',
            r'border\s*=\s*["\']?\d+["\']?',
            r'cellpadding\s*=\s*["\']?\d+["\']?',
            r'cellspacing\s*=\s*["\']?\d+["\']?',
        ]
        
        for pattern in html_attributes:
            cleaned = re.sub(pattern, '', cleaned, flags=re.IGNORECASE)
        
        # Remove tags HTML vazias ou problemáticas (mas preserva estrutura Markdown)
        # Não remove tags markdown como #, *, -, |
        cleaned = re.sub(r'<br\s*/?>', '\n', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'<p[^>]*>', '\n', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'</p>', '\n', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'<div[^>]*>', '\n', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'</div>', '\n', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'<span[^>]*>', '', cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r'</span>', '', cleaned, flags=re.IGNORECASE)
        
        # Remove múltiplos espaços em branco consecutivos (preserva quebras de linha)
        cleaned = re.sub(r'[ \t]+', ' ', cleaned)
        
        # Normaliza quebras de linha (máximo 2 consecutivas)
        cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
        
        # Remove linhas que são só caracteres técnicos/metadata
        lines = cleaned.split('\n')
        cleaned_lines = []
        for line in lines:
            line = line.strip()
            if not line:
                continue
            # Pula linhas que são só caracteres técnicos
            if re.match(r'^[(),=\s\d.]+$', line):
                continue
            # Pula linhas muito curtas que parecem ser fragmentos
            if len(line) < 3:
                continue
            cleaned_lines.append(line)
        
        result = '\n'.join(cleaned_lines)
        
        # Normaliza espaços finais mas preserva estrutura
        result = result.strip()
        
        return result
