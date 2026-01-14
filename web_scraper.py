"""Web scraping do site da EUTBEM"""
import requests
from bs4 import BeautifulSoup
from typing import List, Dict, Any
import logging
from urllib.parse import urljoin, urlparse
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class WebScraper:
    """Scraper para conteúdo do site da EUTBEM"""
    
    def __init__(self, base_url: str):
        """
        Inicializa o scraper
        
        Args:
            base_url: URL base do site
        """
        self.base_url = base_url
        self.visited_urls = set()
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        })
    
    def scrape_page(self, url: str) -> Dict[str, Any]:
        """
        Faz scraping de uma página específica
        
        Args:
            url: URL da página
            
        Returns:
            Dicionário com conteúdo e metadados
        """
        try:
            if url in self.visited_urls:
                return None
            
            logger.info(f"Fazendo scraping de: {url}")
            response = self.session.get(url, timeout=10)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.content, 'lxml')
            
            # Remove scripts e styles
            for script in soup(["script", "style", "nav", "footer", "header"]):
                script.decompose()
            
            # Extrai título
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ""
            
            # Extrai conteúdo principal
            main_content = self._extract_main_content(soup)
            
            # Extrai metadados
            meta_description = soup.find('meta', attrs={'name': 'description'})
            description = meta_description.get('content', '') if meta_description else ""
            
            self.visited_urls.add(url)
            
            content = f"{title_text}\n\n{description}\n\n{main_content}"
            
            return {
                "content": content.strip(),
                "metadata": {
                    "source": url,
                    "source_type": "website",
                    "title": title_text,
                    "description": description,
                    "domain": urlparse(url).netloc
                }
            }
            
        except requests.exceptions.HTTPError as e:
            if e.response.status_code == 404:
                logger.debug(f"Página não encontrada (404): {url}")
            else:
                logger.warning(f"Erro HTTP {e.response.status_code} ao acessar {url}")
            return None
        except requests.exceptions.RequestException as e:
            logger.warning(f"Erro de conexão ao acessar {url}: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Erro inesperado ao fazer scraping de {url}: {str(e)}")
            return None
    
    def _extract_main_content(self, soup: BeautifulSoup) -> str:
        """Extrai o conteúdo principal da página"""
        # Tenta encontrar o conteúdo principal
        main_selectors = [
            'main',
            'article',
            '[role="main"]',
            '.content',
            '.main-content',
            '#content',
            '#main'
        ]
        
        for selector in main_selectors:
            main = soup.select_one(selector)
            if main:
                return main.get_text(separator='\n', strip=True)
        
        # Se não encontrar, usa o body
        body = soup.find('body')
        if body:
            return body.get_text(separator='\n', strip=True)
        
        return ""
    
    def scrape_site(self, max_pages: int = 50, start_paths: List[str] = None) -> List[Dict[str, Any]]:
        """
        Faz scraping do site inteiro
        
        Args:
            max_pages: Número máximo de páginas para processar
            start_paths: Lista de caminhos para começar (ex: ['/sobre', '/produtos'])
            
        Returns:
            Lista de páginas processadas
        """
        results = []
        
        # URLs iniciais
        urls_to_visit = [self.base_url]
        if start_paths:
            urls_to_visit.extend([urljoin(self.base_url, path) for path in start_paths])
        
        while urls_to_visit and len(results) < max_pages:
            current_url = urls_to_visit.pop(0)
            
            if current_url in self.visited_urls:
                continue
            
            page_data = self.scrape_page(current_url)
            if page_data:
                results.append(page_data)
                
                # Encontra links para visitar
                try:
                    response = self.session.get(current_url, timeout=10)
                    soup = BeautifulSoup(response.content, 'lxml')
                    
                    # Encontra links internos
                    for link in soup.find_all('a', href=True):
                        href = link['href']
                        absolute_url = urljoin(current_url, href)
                        
                        # Verifica se é do mesmo domínio
                        if (urlparse(absolute_url).netloc == urlparse(self.base_url).netloc and
                            absolute_url not in self.visited_urls and
                            absolute_url not in urls_to_visit and
                            len(results) + len(urls_to_visit) < max_pages):
                            urls_to_visit.append(absolute_url)
                except:
                    pass
            
            # Delay para não sobrecarregar o servidor
            time.sleep(1)
        
        logger.info(f"Scraping concluído: {len(results)} páginas processadas")
        return results
    
    def scrape_specific_pages(self, urls: List[str]) -> List[Dict[str, Any]]:
        """
        Faz scraping de páginas específicas
        
        Args:
            urls: Lista de URLs para processar
            
        Returns:
            Lista de páginas processadas (apenas as que foram encontradas)
            
        Nota: Se uma URL não existir ou não puder ser acessada, ela é simplesmente
        ignorada e não causa erro. O método retorna apenas as páginas que foram
        processadas com sucesso.
        """
        results = []
        for url in urls:
            page_data = self.scrape_page(url)
            if page_data:
                results.append(page_data)
                logger.info(f"✅ Processada: {url}")
            else:
                logger.warning(f"⚠️  Não foi possível processar: {url} (página não encontrada ou erro de acesso)")
            time.sleep(1)  # Delay entre requisições
        
        return results
