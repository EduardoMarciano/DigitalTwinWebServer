package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.article;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.DeleteMapping;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PatchMapping;
import org.springframework.web.bind.annotation.PathVariable;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.PutMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/articles")
public class ArticleController {

	@Autowired
	private ArticleService articleService;

	@GetMapping
	public ResponseEntity<@NonNull Page<@NonNull ArticleResponse>> findAll(Pageable pageable) {
		return ResponseEntity.ok(this.articleService.findAll(pageable));
	}

	@GetMapping("/{id}")
	public ResponseEntity<@NonNull ArticleResponse> findById(@PathVariable Long id) {
		return ResponseEntity.ok(this.articleService.findById(id));
	}

	@PostMapping("/search")
	public ResponseEntity<@NonNull Page<@NonNull ArticleResponse>> search(@RequestBody ArticleRequest request, Pageable pageable) {
		if (request == null) {
			return ResponseEntity.ok(this.articleService.findAll(pageable));
		}
		return ResponseEntity.ok(this.articleService.search(request, pageable));
	}

	@PostMapping
	public ResponseEntity<@NonNull ArticleResponse> create(@RequestBody ArticleRequest request) {
		if (request == null) {
			return ResponseEntity.ok(null);
		}
		return ResponseEntity.ok(this.articleService.create(request));
	}

	@PutMapping
	public ResponseEntity<@NonNull ArticleResponse> replace(@RequestBody ArticleRequest request) {
		if (request == null) {
			return ResponseEntity.ok(null);
		}
		return ResponseEntity.ok(this.articleService.replace(request));
	}

	@PatchMapping
	public ResponseEntity<@NonNull ArticleResponse> update(@RequestBody ArticleRequest request) {
		if (request == null) {
			return ResponseEntity.ok(null);
		}
		return ResponseEntity.ok(this.articleService.update(request));
	}

	@DeleteMapping("/{id}")
	public ResponseEntity<@NonNull Void> delete(@PathVariable Long id) {
		this.articleService.delete(id);
		return ResponseEntity.noContent().build();
	}
}
