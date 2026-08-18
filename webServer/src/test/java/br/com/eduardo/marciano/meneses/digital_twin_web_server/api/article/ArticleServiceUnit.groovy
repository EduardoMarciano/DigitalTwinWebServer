package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.Author
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.Tag
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagConverter
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagRequest
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag.TagService
import jakarta.persistence.EntityNotFoundException
import org.springframework.data.domain.PageImpl
import org.springframework.data.domain.PageRequest
import org.springframework.test.util.ReflectionTestUtils
import spock.lang.Specification

import java.time.LocalDateTime

class ArticleServiceUnit extends Specification {

	private ArticleRepository articleRepository = Mock()
	private AuthorService authorService = Mock()
	private TagService tagService = Mock()
	private TagConverter tagConverter = new TagConverter()
	private ArticleService service = new ArticleService()

	def setup() {
		ArticleConverter articleConverter = new ArticleConverter()
		ReflectionTestUtils.setField(articleConverter, "tagConverter", this.tagConverter)
		ReflectionTestUtils.setField(articleConverter, "tagService", this.tagService)
		ReflectionTestUtils.setField(articleConverter, "authorService", this.authorService)
		ReflectionTestUtils.setField(this.service, "articleRepository", this.articleRepository)
		ReflectionTestUtils.setField(this.service, "authorService", this.authorService)
		ReflectionTestUtils.setField(this.service, "tagService", this.tagService)
		ReflectionTestUtils.setField(this.service, "articleConverter", articleConverter)
	}

	def "lists and converts every article in a page"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		Article article = article()

		when:
		def response = this.service.findAll(pageable)

		then:
		1 * this.articleRepository.findAll(pageable) >> new PageImpl<>([article], pageable, 1)
		response.content*.id() == [3L]
	}

	def "returns the article or null when looking it up"() {
		when:
		ArticleResponse response = this.service.findById(id)

		then:
		expectedInteraction * this.articleRepository.findById(id) >> repositoryResponse
		response?.id() == expectedId

		where:
		id   | expectedInteraction | repositoryResponse     | expectedId
		3L   | 1                   | Optional.of(article()) | 3L
		99L  | 1                   | Optional.empty()       | null
	}

	def "returns the article entity when it is required by another service"() {
		given:
		Article article = article()

		when:
		Article result = this.service.findEntityById(3L)

		then:
		1 * this.articleRepository.findById(3L) >> Optional.of(article)
		result.is(article)
	}

	def "fails when another service requires an unknown article"() {
		when:
		this.service.findEntityById(id)

		then:
		expectedInteraction * this.articleRepository.findById(id) >> Optional.empty()
		EntityNotFoundException exception = thrown()
		exception.message == "Article not found: ${id}"

		where:
		id   | expectedInteraction
		99L  | 1
	}

	def "creates an article from nested author and tag requests"() {
		given:
		ArticleRequest request = request(null)

		when:
		ArticleResponse response = this.service.create(request)

		then:
		1 * this.articleRepository.save(_ as Article) >> { Article savedArticle ->
			assert savedArticle.id == null
			assert savedArticle.author.id == 1L
			assert savedArticle.tags*.id == [2L]
			savedArticle.id = 3L
			savedArticle.createdAt = LocalDateTime.parse("2026-08-16T18:00:00")
			savedArticle.updatedAt = LocalDateTime.parse("2026-08-16T18:00:01")
			savedArticle
		}
		1 * this.authorService.findEntityByRequestAuthor(request.author()) >> new Author(1L)
		1 * this.tagService.findEntitiesByRequestTags(request.tags()) >> ([new Tag(2L, "spring-boot")] as Set)
		response.id() == 3L
		response.authorId() == 1L
		response.tags()*.id() == [2L]
	}

	def "creates an article without tags when tags are absent"() {
		given:
		ArticleRequest request = new ArticleRequest(
				null, "article-slug", "Article title", "Article description", "Article body",
				new AuthorRequest(1L, null, null), null)

		when:
		ArticleResponse response = this.service.create(request)

		then:
		1 * this.articleRepository.save(_ as Article) >> { Article savedArticle ->
			savedArticle.id = 3L
			savedArticle
		}
		1 * this.authorService.findEntityByRequestAuthor(request.author()) >> new Author(1L)
		0 * this.tagService._
		response.tags().isEmpty()
	}

	def "searches using nested relation identifiers and ignores incomplete tags"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		ArticleRequest request = new ArticleRequest(
				3L,
				"article-slug",
				"title",
				"description",
				"body",
				new AuthorRequest(1L, null, null),
				[new TagRequest(2L, null), new TagRequest(null, null), null] as Set)

		when:
		def response = this.service.search(request, pageable)

		then:
		1 * this.articleRepository.search(
				3L, "article-slug", "title", "description", "body", 1L, true, [2L] as Set, pageable) >>
				new PageImpl<>([article()], pageable, 1)
		response.content*.id() == [3L]
	}

	def "searches without relation filters when author and tags are absent"() {
		given:
		PageRequest pageable = PageRequest.of(0, 20)
		ArticleRequest request = new ArticleRequest(null, null, null, null, null, null, null)

		when:
		def response = this.service.search(request, pageable)

		then:
		1 * this.articleRepository.search(
				null, null, null, null, null, null, false, Set.of(), pageable) >>
				new PageImpl<>([], pageable, 0)
		response.isEmpty()
	}

	def "replace creates an article when the identifier does not exist"() {
		given:
		ArticleRequest request = request(9L)

		when:
		ArticleResponse response = this.service.replace(request)

		then:
		1 * this.articleRepository.findById(9L) >> Optional.empty()
		1 * this.authorService.findEntityByRequestAuthor(request.author()) >> new Author(1L)
		1 * this.tagService.findEntitiesByRequestTags(request.tags()) >> ([new Tag(2L, "spring-boot")] as Set)
		1 * this.articleRepository.save(_ as Article) >> { Article savedArticle -> savedArticle }
		response.id() == 9L
	}

	def "updates every supplied field of an existing article"() {
		given:
		Article existingArticle = article()
		Author updatedAuthor = new Author(4L)
		ArticleRequest request = new ArticleRequest(
				3L,
				"updated-slug",
				"Updated title",
				"Updated description",
				"Updated body",
				new AuthorRequest(4L, null, null),
				[new TagRequest(5L, "testing")] as Set)

		when:
		ArticleResponse response = this.service.update(request)

		then:
		1 * this.articleRepository.findById(3L) >> Optional.of(existingArticle)
		1 * this.authorService.findEntityById(4L) >> updatedAuthor
		1 * this.tagService.findEntitiesByRequestTags(request.tags()) >> ([new Tag(5L, "testing")] as Set)
		1 * this.articleRepository.save(existingArticle) >> existingArticle
		response.slug() == "updated-slug"
		response.title() == "Updated title"
		response.description() == "Updated description"
		response.body() == "Updated body"
		response.authorId() == 4L
		response.tags()*.id() == [5L]
	}

	def "preserves omitted fields during an update"() {
		given:
		Article existingArticle = article()
		ArticleRequest request = new ArticleRequest(3L, null, "Updated title", null, null, null, null)

		when:
		ArticleResponse response = this.service.update(request)

		then:
		1 * this.articleRepository.findById(3L) >> Optional.of(existingArticle)
		1 * this.articleRepository.save(existingArticle) >> existingArticle
		0 * this.authorService._
		response.slug() == "article-slug"
		response.title() == "Updated title"
		response.description() == "Article description"
		response.body() == "Article body"
		response.tags()*.id() == [2L]
	}

	def "fails without saving when updating an unknown article"() {
		given:
		ArticleRequest request = new ArticleRequest(99L, null, "Updated title", null, null, null, null)

		when:
		this.service.update(request)

		then:
		1 * this.articleRepository.findById(99L) >> Optional.empty()
		0 * this.articleRepository.save(_)
		EntityNotFoundException exception = thrown()
		exception.message == "Article not found."
	}

	def "deletes an existing article"() {
		given:
		Article existingArticle = article()

		when:
		this.service.delete(3L)

		then:
		1 * this.articleRepository.findById(3L) >> Optional.of(existingArticle)
		1 * this.articleRepository.delete(existingArticle)
	}

	def "fails when deleting an unknown article"() {
		when:
		this.service.delete(id)

		then:
		expectedInteraction * this.articleRepository.findById(id) >> Optional.empty()
		0 * this.articleRepository.delete(_)
		EntityNotFoundException exception = thrown()
		exception.message == "Article not found: ${id}"

		where:
		id   | expectedInteraction
		99L  | 1
	}

	private static ArticleRequest request(Long id) {
		return new ArticleRequest(
				id,
				"article-slug",
				"Article title",
				"Article description",
				"Article body",
				new AuthorRequest(1L, null, null),
				[new TagRequest(2L, "spring-boot")] as Set)
	}

	private static Article article() {
		return new Article(
				id: 3L,
				slug: "article-slug",
				title: "Article title",
				description: "Article description",
				body: "Article body",
				author: new Author(1L),
				tags: [new Tag(2L, "spring-boot")] as Set,
				createdAt: LocalDateTime.parse("2026-08-16T18:00:00"),
				updatedAt: LocalDateTime.parse("2026-08-16T18:00:01")
		)
	}
}
