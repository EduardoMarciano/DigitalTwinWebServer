package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleService
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService
import jakarta.persistence.EntityNotFoundException
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class CommentServiceUnit extends Specification {

	private CommentRepository commentRepository = Mock()
	private AuthorService authorService = Mock()
	private ArticleService articleService = Mock()
	private CommentService service = new CommentService()

	def setup() {
		CommentConverter commentConverter = new CommentConverter()
		ReflectionTestUtils.setField(commentConverter, "authorService", this.authorService)
		ReflectionTestUtils.setField(commentConverter, "articleService", this.articleService)
		ReflectionTestUtils.setField(this.service, "commentRepository", this.commentRepository)
		ReflectionTestUtils.setField(this.service, "authorService", this.authorService)
		ReflectionTestUtils.setField(this.service, "articleService", this.articleService)
		ReflectionTestUtils.setField(this.service, "commentConverter", commentConverter)
	}

	def "creates a comment with its author and article"() {
		given:
		CommentRequest request = new CommentRequest(
				null, "Comment body",
				new AuthorRequest(1L, null, null),
				new ArticleRequest(2L, null, null, null, null, null, null))

		when:
		CommentResponse response = this.service.create(request)

		then:
		1 * this.authorService.findEntityByRequestAuthor(_) >> new Author(1L)
		1 * this.articleService.findEntityById(2L) >> new Article(2L)
		1 * this.commentRepository.save(_ as Comment) >> { Comment comment ->
			assert comment.id == null
			assert comment.author.id == 1L
			assert comment.article.id == 2L
			comment.id = 3L
			comment.createdAt = LocalDateTime.parse("2026-08-16T18:00:00")
			comment.updatedAt = LocalDateTime.parse("2026-08-16T18:00:01")
			comment
		}
		response == new CommentResponse(
				3L,
				"Comment body",
				1L,
				2L,
				LocalDateTime.parse("2026-08-16T18:00:00"),
				LocalDateTime.parse("2026-08-16T18:00:01"))
	}

	def "partially updates only supplied comment fields"() {
		given:
		Comment comment = comment()
		CommentRequest request = new CommentRequest(3L, "Updated body", null, null)

		when:
		CommentResponse response = this.service.update(request)

		then:
		1 * this.commentRepository.findById(3L) >> Optional.of(comment)
		1 * this.commentRepository.save(comment) >> comment
		response.body() == "Updated body"
		response.authorId() == 1L
		response.articleId() == 2L
	}

	def "preserves relationships when partial update references have no identifier"() {
		given:
		Comment comment = comment()
		CommentRequest request = new CommentRequest(
				3L,
				null,
				new AuthorRequest(null, null, null),
				new ArticleRequest(null, null, null, null, null, null, null))

		when:
		CommentResponse response = this.service.update(request)

		then:
		1 * this.commentRepository.findById(3L) >> Optional.of(comment)
		0 * this.authorService.findEntityById(_)
		0 * this.articleService.findEntityById(_)
		1 * this.commentRepository.save(comment) >> comment
		response.body() == "Comment body"
		response.authorId() == 1L
		response.articleId() == 2L
	}

	def "lists comments by article identifier without validating the article"() {
		given:
		Comment comment = comment()

		when:
		List<CommentResponse> responses = this.service.findByArticleId(2L)

		then:
		1 * this.commentRepository.findByArticleId(2L) >> [comment]
		0 * this.articleService._
		responses*.id() == [3L]
	}

	def "replace creates a comment when the identifier does not exist"() {
		given:
		Author author = new Author(id: 1L)
		Article article = new Article(id: 2L)
		CommentRequest request = new CommentRequest(
				99L, "Body",
				new AuthorRequest(1L, null, null),
				new ArticleRequest(2L, null, null, null, null, null, null))

		when:
		CommentResponse response = this.service.replace(request)

		then:
		1 * this.commentRepository.findById(99L) >> Optional.empty()
		1 * this.authorService.findEntityByRequestAuthor(_) >> author
		1 * this.articleService.findEntityById(2L) >> article
		1 * this.commentRepository.save({ Comment comment ->
			comment.id == 99L && comment.author.id == author.id && comment.article.id == article.id
		}) >> { Comment comment -> comment }
		response.id() == 99L
	}

	def "fails when updating an unknown comment"() {
		given:
		CommentRequest request = new CommentRequest(99L, "Body", null, null)

		when:
		this.service.update(request)

		then:
		1 * this.commentRepository.findById(99L) >> Optional.empty()
		0 * this.commentRepository.save(_)
		EntityNotFoundException exception = thrown()
		exception.message == "Comment was not found: 99"
	}

	def "fails when deleting an unknown comment"() {
		when:
		this.service.delete(id)

		then:
		expectedInteraction * this.commentRepository.findById(id) >> Optional.empty()
		EntityNotFoundException exception = thrown()
		exception.message == "Comment was not found: ${id}"

		where:
		id   | expectedInteraction
		99L  | 1
	}

	private static Comment comment() {
		return new Comment(
				id: 3L,
				body: "Comment body",
				author: new Author(id: 1L),
				article: new Article(id: 2L),
				createdAt: LocalDateTime.parse("2026-08-16T18:00:00"),
				updatedAt: LocalDateTime.parse("2026-08-16T18:00:01")
		)
	}
}
