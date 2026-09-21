package br.com.eduardo.marciano.meneses.digital_twin_web_server.api.tag;

import org.jspecify.annotations.NonNull;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.data.domain.Page;
import org.springframework.data.domain.Pageable;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;

@RestController
@RequestMapping("/tags")
public class TagController {

	@Autowired
	private TagService tagService;

	@GetMapping
	public ResponseEntity<@NonNull Page<@NonNull TagResponse>> findAll(Pageable pageable) {
		return ResponseEntity.ok(this.tagService.findAll(pageable));
	}
}
