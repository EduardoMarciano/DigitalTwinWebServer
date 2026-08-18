package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.comment;

import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.Article;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article.ArticleService;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorRequest;
import br.com.eduardo.marciano.meneses.digital_twin_web_server.api.author.AuthorService;
import jakarta.persistence.EntityNotFoundException;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;

import java.util.List;

@Service
public class CommentService {

	@Autowired
	private AuthorService authorService;

	@Autowired
	private ArticleService articleService;

	@Autowired
	private CommentConverter commentConverter;

    @Autowired
    private CommentRepository commentRepository;

    @Transactional(readOnly = true)
    public Comment findEntityById(Long id) {
        Comment comment = this.commentRepository.findById(id).orElse(null);
        if (comment == null) {
            throw new EntityNotFoundException("Comment was not found: " + id);
        }
        return comment;
    }

	@Transactional(readOnly = true)
	public List<CommentResponse> findByArticleId(Long articleId) {
        //Quando ler isso agente, pode alterar para que seja uma query com @query
		return this.commentRepository.findAllByArticleIdOrderByCreatedAtAsc(articleId).stream()
                .map(this.commentConverter::toDTO).toList();
	}

	@Transactional
	public CommentResponse create(CommentRequest request) {
        Comment comment = this.commentConverter.toEntity(request);
		return this.commentConverter.toDTO(this.commentRepository.save(comment));
	}

    @Transactional
    public CommentResponse replace(CommentRequest request) {
        Comment comment = this.commentRepository.findById(request.id()).orElse(null);
        if (comment == null) {
            return this.create(request);
        }
        return this.update(comment, request);
    }

    @Transactional
    public CommentResponse update(CommentRequest request) {
        return this.update(this.commentRepository.findById(request.id()).orElse(null), request);
    }

    private CommentResponse update(Comment comment, CommentRequest request) {
        if (comment == null) {
            throw new EntityNotFoundException("Comment was not found.");
        }
		if (request.body() != null) {
			comment.setBody(request.body());
		}
		AuthorRequest requestAuthor = request.author();
		if (requestAuthor != null && requestAuthor.id() != null) {
			comment.setAuthor(this.authorService.findEntityById(requestAuthor.id()));
		}
		ArticleRequest requestArticle = request.article();
		if (requestArticle != null && requestArticle.id() != null) {
			comment.setArticle(this.articleService.findEntityById(requestArticle.id()));
		}
		return this.commentConverter.toDTO(this.commentRepository.save(comment));
	}

	@Transactional
	public void delete(Long id) {
		Comment comment = this.findEntityById(id);
		this.commentRepository.delete(comment);
	}
}
