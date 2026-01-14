"""Geração de embeddings usando OpenAI"""
from typing import List, Dict, Any
import openai
import logging
from openai import OpenAI

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class EmbeddingGenerator:
    """Gerador de embeddings usando OpenAI"""
    
    def __init__(self, api_key: str, model: str = "text-embedding-3-small"):
        """
        Inicializa o gerador de embeddings
        
        Args:
            api_key: Chave da API OpenAI
            model: Modelo de embedding a usar
        """
        self.client = OpenAI(api_key=api_key)
        self.model = model
    
    def generate_embedding(self, text: str) -> List[float]:
        """
        Gera embedding para um texto
        
        Args:
            text: Texto para gerar embedding
            
        Returns:
            Lista de valores do embedding
        """
        try:
            # Limita o tamanho do texto (modelos têm limite)
            max_chars = 8000  # Limite seguro para embeddings
            if len(text) > max_chars:
                text = text[:max_chars]
            
            response = self.client.embeddings.create(
                model=self.model,
                input=text
            )
            
            return response.data[0].embedding
            
        except Exception as e:
            logger.error(f"Erro ao gerar embedding: {str(e)}")
            raise
    
    def generate_embeddings_batch(self, texts: List[str], batch_size: int = 100) -> List[List[float]]:
        """
        Gera embeddings para múltiplos textos em batch
        
        Args:
            texts: Lista de textos
            batch_size: Tamanho do batch
            
        Returns:
            Lista de embeddings
        """
        all_embeddings = []
        
        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            logger.info(f"Gerando embeddings para batch {i//batch_size + 1} ({len(batch)} textos)")
            
            try:
                # Limita tamanho dos textos
                processed_batch = []
                for text in batch:
                    if len(text) > 8000:
                        text = text[:8000]
                    processed_batch.append(text)
                
                response = self.client.embeddings.create(
                    model=self.model,
                    input=processed_batch
                )
                
                batch_embeddings = [item.embedding for item in response.data]
                all_embeddings.extend(batch_embeddings)
                
            except Exception as e:
                logger.error(f"Erro no batch {i//batch_size + 1}: {str(e)}")
                # Tenta gerar um por um se o batch falhar
                for text in batch:
                    try:
                        embedding = self.generate_embedding(text)
                        all_embeddings.append(embedding)
                    except:
                        all_embeddings.append(None)
        
        return all_embeddings
    
    def add_embeddings_to_chunks(self, chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Adiciona embeddings aos chunks
        
        Args:
            chunks: Lista de chunks com 'content'
            
        Returns:
            Lista de chunks com embeddings adicionados
        """
        texts = [chunk["content"] for chunk in chunks]
        embeddings = self.generate_embeddings_batch(texts)
        
        for chunk, embedding in zip(chunks, embeddings):
            if embedding:
                chunk["embedding"] = embedding
            else:
                logger.warning(f"Embedding não gerado para chunk")
        
        logger.info(f"Embeddings adicionados a {len([c for c in chunks if 'embedding' in c])} chunks")
        return chunks
