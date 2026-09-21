package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleService
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

class CommentConverterUnit extends Specification {

	private ArticleService articleService = Mock()
	private AuthorService authorService = Mock()
	private CommentConverter converter = new CommentConverter()

	def setup() {
		ReflectionTestUtils.setField(this.converter, "articleService", this.articleService)
		ReflectionTestUtils.setField(this.converter, "authorService", this.authorService)
	}

	def "builds the comment from the resolved references"() {
		given:
		AuthorRequest authorRequest = new AuthorRequest(1L, null, null)
		ArticleRequest articleRequest = new ArticleRequest(2L, null, null, null, null, null, null)
		CommentRequest request = new CommentRequest(null, "Comment body", authorRequest, articleRequest)
		Article article = new Article(2L)
		Author author = new Author(1L)

		when:
		Comment comment = this.converter.toEntity(request)

		then:
		1 * this.articleService.findEntityById(2L) >> article
		1 * this.authorService.findEntityByRequestAuthor(authorRequest) >> author
		comment.body == "Comment body"
		comment.article.is(article)
		comment.author.is(author)
	}

	def "rejects a request whose article reference is #description"() {
		given:
		CommentRequest request = new CommentRequest(
				null, "Comment body", new AuthorRequest(1L, null, null), articleRequest)

		when:
		this.converter.toEntity(request)

		then:
		0 * this.articleService._
		0 * this.authorService._
		IllegalArgumentException exception = thrown()
		exception.message == "A comment request must provide an article id"

		where:
		description   | articleRequest
		"missing"     | null
		"without id"  | new ArticleRequest(null, null, null, null, null, null, null)
	}
}
